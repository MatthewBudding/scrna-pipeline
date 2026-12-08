"""Typed, validated configuration.

A run is fully described by two YAML files:

* ``config/pipeline.yaml``: pipeline-wide defaults (paths, stage parameters).
* ``config/datasets/<name>.yaml``: the dataset (source, checksum, format) plus
  optional per-stage parameter overrides.

The two are deep-merged (dataset wins) and validated with Pydantic, so a typo
in a parameter name fails at load time instead of halfway through a run.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class SourceConfig(_Strict):
    uri: str = Field(description="http(s) URL or local path to the raw data")
    sha256: str | None = Field(
        default=None, description="Expected SHA-256 of the source file; verified at ingest"
    )
    format: Literal["10x_mtx_tar", "10x_mtx_dir"]
    matrix_subdir: str = Field(
        default=".", description="Directory (inside the archive/dir) holding the mtx files"
    )

    @field_validator("sha256")
    @classmethod
    def _hex_sha(cls, v: str | None) -> str | None:
        if v is not None and (len(v) != 64 or any(c not in "0123456789abcdef" for c in v.lower())):
            raise ValueError("sha256 must be a 64-character hex digest")
        return v.lower() if v else v

    @property
    def is_remote(self) -> bool:
        return self.uri.startswith(("http://", "https://"))


class DatasetConfig(_Strict):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    description: str = ""
    organism: str = "human"
    source: SourceConfig


# --------------------------------------------------------------------------- #
# Stage parameters
# --------------------------------------------------------------------------- #
class IngestParams(_Strict):
    var_names: Literal["gene_symbols", "gene_ids"] = "gene_symbols"


class QCParams(_Strict):
    mito_prefix: str = "MT-"
    min_genes: int = Field(default=200, ge=0)
    max_genes: int | None = Field(default=2500, ge=1)
    min_counts: int | None = Field(default=None, ge=0)
    max_counts: int | None = Field(default=None, ge=1)
    max_pct_mt: float | None = Field(default=5.0, ge=0, le=100)
    min_cells: int = Field(default=3, ge=0)
    detect_doublets: bool = True
    expected_doublet_rate: float = Field(default=0.05, gt=0, lt=1)
    random_state: int = 0

    @model_validator(mode="after")
    def _bounds(self) -> QCParams:
        if self.max_genes is not None and self.max_genes <= self.min_genes:
            raise ValueError("qc.max_genes must be greater than qc.min_genes")
        if (
            self.min_counts is not None
            and self.max_counts is not None
            and self.max_counts <= self.min_counts
        ):
            raise ValueError("qc.max_counts must be greater than qc.min_counts")
        return self


class NormalizeParams(_Strict):
    target_sum: float = Field(default=1e4, gt=0)
    n_top_genes: int = Field(default=2000, ge=10)
    hvg_flavor: Literal["seurat", "cell_ranger"] = "seurat"
    scale_max_value: float | None = Field(default=10.0, gt=0)


class ClusterParams(_Strict):
    n_pcs: int = Field(default=40, ge=2)
    n_neighbors: int = Field(default=10, ge=2)
    resolution: float = Field(default=1.0, gt=0)
    random_state: int = 0
    compute_umap: bool = True


class AnnotateParams(_Strict):
    method: Literal["markers"] = "markers"
    markers: dict[str, list[str]] = Field(default_factory=dict)
    min_score: float = 0.0
    min_margin: float = Field(default=0.0, ge=0)
    unclaimed_warn_fraction: float = Field(default=0.05, gt=0, le=1)
    standardize_scores: bool = True
    random_state: int = 0

    @field_validator("markers")
    @classmethod
    def _non_empty_lists(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        for cell_type, genes in v.items():
            if not genes:
                raise ValueError(f"marker list for {cell_type!r} is empty")
        return v


class StageParams(_Strict):
    ingest: IngestParams = IngestParams()
    qc: QCParams = QCParams()
    normalize: NormalizeParams = NormalizeParams()
    cluster: ClusterParams = ClusterParams()
    annotate: AnnotateParams = AnnotateParams()
    # The report stage has no tunable parameters (yet); kept for symmetry.
    report: dict[str, Any] = Field(default_factory=dict)


class PathsConfig(_Strict):
    data_root: Path = Path("data")
    reports_root: Path = Path("reports")


class PipelineConfig(_Strict):
    paths: PathsConfig = PathsConfig()
    params: StageParams = StageParams()
    dataset: DatasetConfig

    @model_validator(mode="after")
    def _annotate_needs_markers(self) -> PipelineConfig:
        if self.params.annotate.method == "markers" and not self.params.annotate.markers:
            raise ValueError(
                "annotate.method is 'markers' but no markers are configured; "
                "add params.annotate.markers to the dataset config"
            )
        return self

    def stage_params(self, stage: str) -> dict[str, Any]:
        """JSON-serialisable parameters for one stage (used for versioning)."""
        p = getattr(self.params, stage)
        return p.model_dump(mode="json") if isinstance(p, BaseModel) else dict(p)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    return data


def load_config(pipeline_path: str | Path, dataset_path: str | Path) -> PipelineConfig:
    """Load and validate the merged pipeline + dataset configuration."""
    pipeline_raw = _read_yaml(Path(pipeline_path))
    dataset_raw = _read_yaml(Path(dataset_path))

    unknown = set(dataset_raw) - {"dataset", "params"}
    if unknown:
        raise ValueError(f"{dataset_path}: unexpected top-level keys {sorted(unknown)}")

    merged = _deep_merge(pipeline_raw, {"params": dataset_raw.get("params", {})})
    merged["dataset"] = dataset_raw.get("dataset")

    paths = merged.setdefault("paths", {})
    if env_data := os.environ.get("SCRNA_DATA_ROOT"):
        paths["data_root"] = env_data
    if env_reports := os.environ.get("SCRNA_REPORTS_ROOT"):
        paths["reports_root"] = env_reports

    return PipelineConfig.model_validate(merged)
