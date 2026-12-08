"""Normalize: library-size normalization, log1p, HVG selection, scaling.

Outputs
-------
normalized.h5ad
    X        scaled expression of highly variable genes (input to PCA)
    .raw     log-normalized expression of *all* genes (used for marker scoring)
hvg.parquet   per-gene HVG statistics for all genes

Raw counts are not duplicated here: the QC artifact is their single source of truth.
"""

from __future__ import annotations

import scanpy as sc

from scrna_pipeline import io
from scrna_pipeline.config import NormalizeParams


def run(ctx) -> None:
    params: NormalizeParams = ctx.params
    adata = io.read_h5ad(ctx.input_path("qc", "filtered.h5ad"))

    sc.pp.normalize_total(adata, target_sum=params.target_sum)
    sc.pp.log1p(adata)

    n_top = min(params.n_top_genes, adata.n_vars)
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top, flavor=params.hvg_flavor)
    hvg_table = adata.var.reset_index(names="gene")[
        ["gene", "means", "dispersions", "dispersions_norm", "highly_variable"]
    ]

    adata.raw = adata
    adata = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata, max_value=params.scale_max_value)

    io.write_h5ad(adata, ctx.output_dir / "normalized.h5ad")
    io.write_parquet(hvg_table, ctx.output_dir / "hvg.parquet")

    ctx.metrics.update(
        {
            "n_cells": int(adata.n_obs),
            "n_hvg": int(adata.n_vars),
            "n_genes_raw": int(adata.raw.n_vars),
        }
    )
