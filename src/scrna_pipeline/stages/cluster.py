"""Cluster: PCA -> kNN graph -> Leiden (+ UMAP for visualisation).

All stochastic steps take ``random_state`` from config so the stage is
reproducible.

Outputs
-------
clustered.h5ad      object with X_pca / X_umap embeddings and ``leiden`` labels
embeddings.parquet  barcode, leiden cluster, UMAP coordinates (if computed)
"""

from __future__ import annotations

import pandas as pd
import scanpy as sc

from scrna_pipeline import io
from scrna_pipeline.config import ClusterParams


def run(ctx) -> None:
    p: ClusterParams = ctx.params
    adata = io.read_h5ad(ctx.input_path("normalize", "normalized.h5ad"))

    n_pcs = min(p.n_pcs, adata.n_obs - 1, adata.n_vars - 1)
    if n_pcs < p.n_pcs:
        ctx.log.warning("n_pcs reduced to fit data", extra={"requested": p.n_pcs, "used": n_pcs})

    sc.pp.pca(adata, n_comps=n_pcs, random_state=p.random_state)
    sc.pp.neighbors(adata, n_neighbors=p.n_neighbors, n_pcs=n_pcs, random_state=p.random_state)
    sc.tl.leiden(
        adata,
        resolution=p.resolution,
        random_state=p.random_state,
        flavor="igraph",
        n_iterations=2,
        directed=False,
        key_added="leiden",
    )

    emb = pd.DataFrame(
        {"barcode": adata.obs_names.astype(str), "leiden": adata.obs["leiden"].astype(str)}
    )
    if p.compute_umap:
        sc.tl.umap(adata, random_state=p.random_state)
        emb["umap_1"] = adata.obsm["X_umap"][:, 0]
        emb["umap_2"] = adata.obsm["X_umap"][:, 1]

    io.write_h5ad(adata, ctx.output_dir / "clustered.h5ad")
    io.write_parquet(emb, ctx.output_dir / "embeddings.parquet")

    sizes = adata.obs["leiden"].value_counts().sort_index(key=lambda s: s.astype(int))
    var_ratio = adata.uns["pca"]["variance_ratio"]
    ctx.metrics.update(
        {
            "n_cells": int(adata.n_obs),
            "n_pcs": int(n_pcs),
            "pca_variance_explained": round(float(var_ratio.sum()), 4),
            "n_clusters": int(sizes.size),
            "cluster_sizes": {str(k): int(v) for k, v in sizes.items()},
        }
    )
