"""QC: per-cell metrics, threshold filtering, schema validation.

Outputs
-------
filtered.h5ad        counts for cells/genes that pass QC
qc_metrics.parquet   one row per *input* cell, with metrics and per-rule pass flags

Keeping every input cell (not just survivors) in ``qc_metrics.parquet`` makes
the filter auditable: you can see exactly which rule removed which cell.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

from scrna_pipeline import io
from scrna_pipeline.config import QCParams
from scrna_pipeline.validation.schemas import validate_qc_metrics


def compute_qc_metrics(adata: AnnData, mito_prefix: str) -> pd.DataFrame:
    """Add standard QC metrics to ``adata.obs``/``adata.var`` and return the per-cell table."""
    symbols = adata.var["gene_symbols"] if "gene_symbols" in adata.var else adata.var_names
    adata.var["mt"] = pd.Index(symbols).astype(str).str.upper().str.startswith(mito_prefix.upper())
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    return pd.DataFrame(
        {
            "barcode": adata.obs_names.astype(str),
            "total_counts": adata.obs["total_counts"].to_numpy(dtype=float),
            "n_genes_by_counts": adata.obs["n_genes_by_counts"].to_numpy(dtype=int),
            "pct_counts_mt": adata.obs["pct_counts_mt"].to_numpy(dtype=float),
        }
    )

def score_doublets(adata: AnnData, params: QCParams) -> pd.DataFrame:
    """Run Scrublet on raw counts; return barcode, doublet_score, predicted_doublet."""
    # Scanpy renamed the seed argument (random_state -> rng) in 1.13; support both.
    seed_arg = "rng" if "rng" in inspect.signature(sc.pp.scrublet).parameters else "random_state"
    sc.pp.scrublet(
        adata,
        expected_doublet_rate=params.expected_doublet_rate,
        verbose=False,
        **{seed_arg: params.random_state},
    )
    return pd.DataFrame(
        {
            "barcode": adata.obs_names.astype(str),
            "doublet_score": adata.obs["doublet_score"].to_numpy(dtype=float),
            "predicted_doublet": adata.obs["predicted_doublet"].to_numpy(dtype=bool),
        }
    )

def apply_cell_filters(metrics: pd.DataFrame, params: QCParams) -> pd.DataFrame:
    """Add one boolean column per rule plus an overall ``passed_qc`` flag."""
    m = metrics.copy()
    n_genes, counts, pct_mt = m["n_genes_by_counts"], m["total_counts"], m["pct_counts_mt"]
    rules = {
        "pass_min_genes": n_genes >= params.min_genes,
        "pass_max_genes": n_genes <= params.max_genes if params.max_genes is not None else True,
        "pass_min_counts": counts >= params.min_counts if params.min_counts is not None else True,
        "pass_max_counts": counts <= params.max_counts if params.max_counts is not None else True,
        "pass_max_pct_mt": pct_mt <= params.max_pct_mt if params.max_pct_mt is not None else True,
        "pass_doublet": ~m["predicted_doublet"] if "predicted_doublet" in m else True,
    }
    for name, mask in rules.items():
        m[name] = np.broadcast_to(np.asarray(mask, dtype=bool), len(m)).copy()
    m["passed_qc"] = m[list(rules)].all(axis=1)
    return m


def filter_adata(adata: AnnData, metrics: pd.DataFrame, params: QCParams) -> AnnData:
    keep = metrics.set_index("barcode").loc[adata.obs_names, "passed_qc"].to_numpy()
    filtered = adata[keep].copy()
    if params.min_cells > 0:
        sc.pp.filter_genes(filtered, min_cells=params.min_cells)
    return filtered


def run(ctx) -> None:
    params: QCParams = ctx.params
    adata = io.read_h5ad(ctx.input_path("ingest", "counts.h5ad"))
    n_cells_in, n_genes_in = adata.n_obs, adata.n_vars

    metrics = compute_qc_metrics(adata, params.mito_prefix)
    if params.detect_doublets:
        metrics = metrics.merge(score_doublets(adata, params), on="barcode", validate="1:1")
    metrics = apply_cell_filters(metrics, params)
    metrics = validate_qc_metrics(metrics)
    filtered = filter_adata(adata, metrics, params)

    if filtered.n_obs == 0:
        raise RuntimeError("QC removed every cell; check thresholds in the config")

    io.write_h5ad(filtered, ctx.output_dir / "filtered.h5ad")
    io.write_parquet(metrics, ctx.output_dir / "qc_metrics.parquet")

    rule_cols = [c for c in metrics.columns if c.startswith("pass_")]
    ctx.metrics.update(
        {
            "n_cells_in": int(n_cells_in),
            "n_cells_out": int(filtered.n_obs),
            "frac_cells_retained": round(filtered.n_obs / n_cells_in, 4),
            "n_genes_in": int(n_genes_in),
            "n_genes_out": int(filtered.n_vars),
            "n_mito_genes": int(adata.var["mt"].sum()),
            "cells_failing_rule": {c[5:]: int((~metrics[c]).sum()) for c in rule_cols},
            "median_genes_per_cell": float(metrics["n_genes_by_counts"].median()),
            "median_counts_per_cell": float(metrics["total_counts"].median()),
            "median_pct_mt": round(float(metrics["pct_counts_mt"].median()), 3),
        }
    )
