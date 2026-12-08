"""Shared fixtures: a small synthetic 10x dataset with known structure.

The synthetic data has three cell populations, each over-expressing its own
block of marker genes, plus mitochondrial genes and a handful of deliberately
low-quality (high-mito) cells. That's enough to exercise every stage end to
end in a few seconds, with ground truth to assert against.
"""

from __future__ import annotations

import tarfile
from pathlib import Path

import numpy as np
import pytest
import scipy.io
import scipy.sparse as sp
import yaml
from anndata import AnnData

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_CONFIG = REPO_ROOT / "config" / "pipeline.yaml"

POPULATIONS = ("Alpha", "Beta", "Gamma")
CELLS_PER_POP = 80
MARKERS_PER_POP = 8
N_BACKGROUND = 150
N_MITO = 10
N_BAD_CELLS = 6  # high-mito cells that QC should remove


def _gene_names() -> list[str]:
    genes = [f"{pop.upper()}{i}" for pop in POPULATIONS for i in range(MARKERS_PER_POP)]
    genes += [f"GENE{i}" for i in range(N_BACKGROUND)]
    genes += [f"MT-{i}" for i in range(N_MITO)]
    return genes


def make_synthetic_counts(seed: int = 0) -> tuple[sp.csr_matrix, list[str], list[str], list[str]]:
    """Return (cells x genes counts, gene symbols, barcodes, true population per cell)."""
    rng = np.random.default_rng(seed)
    genes = _gene_names()
    n_cells = CELLS_PER_POP * len(POPULATIONS)
    # Realistic-ish expression: per-gene baselines span ~2 orders of magnitude
    # (log-normal), and markers are a fold-change over their own baseline. Giving
    # every marker the same mean would put them all in one bin of Seurat-style
    # HVG selection, where they'd only be ranked against each other.
    baseline = np.clip(rng.lognormal(mean=-0.5, sigma=1.0, size=len(genes)), 0.05, 8.0)
    rate = np.tile(baseline, (n_cells, 1))
    labels: list[str] = []
    for p, pop in enumerate(POPULATIONS):
        rows = slice(p * CELLS_PER_POP, (p + 1) * CELLS_PER_POP)
        cols = slice(p * MARKERS_PER_POP, (p + 1) * MARKERS_PER_POP)
        rate[rows, cols] = np.maximum(baseline[cols] * 8.0, 2.0)
        labels += [pop] * CELLS_PER_POP
    mito = slice(len(genes) - N_MITO, len(genes))
    rate[:, mito] = 0.3
    rate[:N_BAD_CELLS, mito] = 40.0  # dying cells: very high mitochondrial fraction
    counts = rng.poisson(rate).astype(np.float32)

    bases = np.array(list("ACGT"))
    barcodes = sorted({"".join(rng.choice(bases, 16)) + "-1" for _ in range(n_cells * 2)})[:n_cells]
    return sp.csr_matrix(counts), genes, barcodes, labels


def write_10x_mtx(
    directory: Path, counts: sp.csr_matrix, genes: list[str], barcodes: list[str]
) -> Path:
    """Write a CellRanger v2-style matrix directory (matrix.mtx, genes.tsv, barcodes.tsv)."""
    directory.mkdir(parents=True, exist_ok=True)
    scipy.io.mmwrite(
        str(directory / "matrix.mtx"), counts.T.tocoo().astype(np.int64), field="integer"
    )
    with open(directory / "genes.tsv", "w") as fh:
        for i, g in enumerate(genes):
            fh.write(f"ENSGSYN{i:06d}\t{g}\n")
    (directory / "barcodes.tsv").write_text("\n".join(barcodes) + "\n")
    return directory


@pytest.fixture(scope="session")
def synthetic_counts():
    return make_synthetic_counts()


@pytest.fixture
def synthetic_adata(synthetic_counts) -> AnnData:
    counts, genes, barcodes, labels = synthetic_counts
    adata = AnnData(X=counts.copy())
    adata.obs_names = barcodes
    adata.var_names = genes
    adata.var["gene_ids"] = [f"ENSGSYN{i:06d}" for i in range(len(genes))]
    adata.var["gene_symbols"] = genes
    adata.obs["truth"] = labels
    return adata


@pytest.fixture
def synthetic_source(tmp_path, synthetic_counts) -> Path:
    """A .tar.gz with the matrix under ``sample/matrix`` (mirrors 10x's own archives)."""
    counts, genes, barcodes, _ = synthetic_counts
    staging = tmp_path / "src"
    write_10x_mtx(staging / "sample" / "matrix", counts, genes, barcodes)
    archive = tmp_path / "synthetic.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(staging / "sample", arcname="sample")
    return archive


@pytest.fixture
def dataset_config(tmp_path, synthetic_source, monkeypatch) -> Path:
    """Dataset YAML for the synthetic source, with params scaled down for tiny data."""
    monkeypatch.setenv("SCRNA_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("SCRNA_REPORTS_ROOT", str(tmp_path / "reports"))
    cfg = {
        "dataset": {
            "name": "synthetic",
            "description": "Synthetic 3-population dataset for tests.",
            "source": {
                "uri": str(synthetic_source),
                "format": "10x_mtx_tar",
                "matrix_subdir": "sample/matrix",
            },
        },
        "params": {
            "qc": {
                "min_genes": 20,
                "max_genes": 1000,
                "max_pct_mt": 20.0,
                "min_cells": 3,
                "detect_doublets": False,
            },
            "normalize": {"n_top_genes": 60},
            "cluster": {"n_pcs": 10, "n_neighbors": 15, "resolution": 1.0},
            "annotate": {
                "markers": {
                    pop: [f"{pop.upper()}{i}" for i in range(MARKERS_PER_POP)]
                    for pop in POPULATIONS
                }
            },
        },
    }
    path = tmp_path / "synthetic.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


@pytest.fixture
def cfg(dataset_config):
    from scrna_pipeline.config import load_config

    return load_config(PIPELINE_CONFIG, dataset_config)


