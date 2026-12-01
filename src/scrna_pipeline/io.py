"""Artifact storage: medallion layout, content-addressed versions, atomic writes.

Layout::

    <data_root>/<layer>/<dataset>/<stage>/v=<version>/
        <stage outputs: .h5ad / .parquet / ...>
        manifest.json      # provenance + metrics + output checksums
        _SUCCESS           # written last; an artifact without it is incomplete
    <data_root>/<layer>/<dataset>/<stage>/_LATEST   # pointer to newest version

Versions are deterministic hashes of (stage, parameters, upstream version,
code version). Re-running with the same inputs therefore targets the same
directory, which is what makes stages idempotent and skippable; changing a
parameter produces a new version and leaves earlier artifacts untouched.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import pandas as pd

from scrna_pipeline import __version__
from scrna_pipeline.config import PipelineConfig

STAGE_ORDER: tuple[str, ...] = ("ingest", "qc", "normalize", "cluster", "annotate", "report")

LAYER_FOR_STAGE: dict[str, str] = {
    "ingest": "raw",
    "qc": "clean",
    "normalize": "clean",
    "cluster": "curated",
    "annotate": "curated",
    "report": "curated",
}

SUCCESS_MARKER = "_SUCCESS"
MANIFEST_NAME = "manifest.json"
LATEST_POINTER = "_LATEST"


@dataclass(frozen=True)
class ArtifactRef:
    stage: str
    dataset: str
    version: str
    path: Path

    @property
    def is_complete(self) -> bool:
        return (self.path / SUCCESS_MARKER).is_file()

    def manifest(self) -> dict[str, Any]:
        return json.loads((self.path / MANIFEST_NAME).read_text())


# --------------------------------------------------------------------------- #
# Versioning
# --------------------------------------------------------------------------- #
def _stable_hash(payload: Any, length: int = 12) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:length]


def stage_version_inputs(cfg: PipelineConfig, stage: str, upstream_version: str | None) -> dict:
    """Everything that determines a stage's output. Hash this to get its version."""
    payload: dict[str, Any] = {
        "stage": stage,
        "code_version": __version__,
        "params": cfg.stage_params(stage),
        "upstream": upstream_version,
    }
    if stage == "ingest":
        payload["source"] = cfg.dataset.source.model_dump(mode="json")
    return payload


def plan_versions(cfg: PipelineConfig) -> dict[str, str]:
    """Deterministically compute the version of every stage for this config."""
    versions: dict[str, str] = {}
    upstream: str | None = None
    for stage in STAGE_ORDER:
        versions[stage] = _stable_hash(stage_version_inputs(cfg, stage, upstream))
        upstream = versions[stage]
    return versions


def upstream_stage(stage: str) -> str | None:
    idx = STAGE_ORDER.index(stage)
    return STAGE_ORDER[idx - 1] if idx > 0 else None


def stage_root(data_root: Path, dataset: str, stage: str) -> Path:
    return Path(data_root) / LAYER_FOR_STAGE[stage] / dataset / stage


def artifact_ref(
    cfg: PipelineConfig, stage: str, versions: dict[str, str] | None = None
) -> ArtifactRef:
    versions = versions or plan_versions(cfg)
    version = versions[stage]
    path = stage_root(cfg.paths.data_root, cfg.dataset.name, stage) / f"v={version}"
    return ArtifactRef(stage=stage, dataset=cfg.dataset.name, version=version, path=path)


# --------------------------------------------------------------------------- #
# Atomic writes
# --------------------------------------------------------------------------- #
@contextmanager
def staging_dir(final: Path, overwrite: bool = False) -> Iterator[Path]:
    """Yield a temporary sibling directory; atomically move it to ``final`` on success.

    If the body raises, the temporary directory is removed and ``final`` is
    left exactly as it was, so a crashed or retried task never leaves a
    half-written artifact that downstream stages could mistake for a good one.
    """
    final = Path(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.parent / f".tmp-{final.name}-{uuid.uuid4().hex[:8]}"
    tmp.mkdir()
    try:
        yield tmp
        if final.exists():
            if not overwrite:
                raise FileExistsError(f"{final} already exists")
            trash = final.parent / f".trash-{final.name}-{uuid.uuid4().hex[:8]}"
            os.replace(final, trash)
            os.replace(tmp, final)
            shutil.rmtree(trash, ignore_errors=True)
        else:
            os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def mark_success(path: Path) -> None:
    (Path(path) / SUCCESS_MARKER).write_text("")


def update_latest(ref: ArtifactRef) -> None:
    pointer = ref.path.parent / LATEST_POINTER
    tmp = pointer.with_suffix(f".{uuid.uuid4().hex[:8]}")
    tmp.write_text(ref.version + "\n")
    os.replace(tmp, pointer)


def read_latest(data_root: Path, dataset: str, stage: str) -> str | None:
    pointer = stage_root(data_root, dataset, stage) / LATEST_POINTER
    return pointer.read_text().strip() if pointer.is_file() else None


# --------------------------------------------------------------------------- #
# File helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_h5ad(adata: ad.AnnData, path: Path) -> Path:
    adata.write_h5ad(path, compression="gzip")
    return path


def read_h5ad(path: Path) -> ad.AnnData:
    return ad.read_h5ad(path)


def write_parquet(df: pd.DataFrame, path: Path) -> Path:
    df.to_parquet(path, index=False, engine="pyarrow")
    return path


def read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path, engine="pyarrow")


def write_json(obj: Any, path: Path) -> Path:
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
    return path
