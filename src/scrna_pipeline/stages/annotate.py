"""Annotate: map Leiden clusters to cell types via marker-gene scores.

For each configured cell type, every cell gets a gene-set score
(``sc.tl.score_genes``: mean expression of the markers minus a matched random
control set, computed on log-normalized data). Each cluster is then labelled
with the cell type whose mean score in that cluster is highest; clusters
whose best score is ``<= min_score`` are labelled ``"Unknown"``.

With ``standardize_scores`` (the default) each cell type's score is z-scored
across cells first. Raw gene-set scores are not comparable between cell
types: highly expressed markers (e.g. NK's GNLY/NKG7) dominate an argmax and
pull in neighbouring populations such as cytotoxic CD8 T cells. After
standardisation a cluster is compared on how *unusually* high each signature
is, not on absolute expression.

Cluster-level (not cell-level) assignment is deliberate: it is robust to the
sparsity of individual cells and matches how PBMC annotation is usually done.

Outputs
-------
annotated.h5ad               clustered object + ``cell_type`` and score columns in obs
cluster_annotations.parquet  one row per cluster: size, label, score per cell type
cells.parquet                one row per cell: cluster, cell type, QC metrics, UMAP
"""

from __future__ import annotations

import pandas as pd
import scanpy as sc

from scrna_pipeline import io
from scrna_pipeline.config import AnnotateParams

UNKNOWN = "Unknown"


def _score_column(cell_type: str) -> str:
    return "score__" + "".join(c if c.isalnum() else "_" for c in cell_type)


def score_cell_types(
    adata, markers: dict[str, list[str]], random_state: int, log
) -> dict[str, str]:
    """Add one score column per cell type to ``adata.obs``; return {cell_type: column}."""
    available = set(adata.raw.var_names if adata.raw is not None else adata.var_names)
    columns: dict[str, str] = {}
    for cell_type, genes in markers.items():
        present = [g for g in genes if g in available]
        missing = sorted(set(genes) - set(present))
        if missing:
            log.warning(
                "marker genes not found", extra={"cell_type": cell_type, "missing": missing}
            )
        if not present:
            log.warning(
                "skipping cell type with no available markers", extra={"cell_type": cell_type}
            )
            continue
        col = _score_column(cell_type)
        sc.tl.score_genes(
            adata,
            present,
            score_name=col,
            use_raw=adata.raw is not None,
            random_state=random_state,
        )
        columns[cell_type] = col
    if not columns:
        raise RuntimeError("no cell type had any marker genes present in the data")
    return columns


def standardize_scores(obs: pd.DataFrame, columns: dict[str, str]) -> None:
    """Z-score each score column in place (constant columns become 0)."""
    for col in columns.values():
        std = obs[col].std()
        obs[col] = (obs[col] - obs[col].mean()) / std if std > 0 else 0.0


def label_clusters(
    obs: pd.DataFrame,
    columns: dict[str, str],
    cluster_key: str,
    min_score: float,
    min_margin: float = 0.0,
) -> pd.DataFrame:
    """Return one row per cluster with mean scores, the winning label and its score."""
    means = obs.groupby(cluster_key, observed=True)[list(columns.values())].mean()
    means.columns = list(columns.keys())
    best_type = means.idxmax(axis=1)
    best_score = means.max(axis=1)
    runner_up = means.apply(lambda r: r.nlargest(2).index[-1], axis=1)
    margin = best_score - means.apply(lambda r: r.nlargest(2).iloc[-1], axis=1)
    table = pd.DataFrame(
        {
            "cluster": means.index.astype(str),
            "n_cells": obs[cluster_key].value_counts().reindex(means.index).to_numpy(),
            "cell_type": best_type.where(best_score > min_score, UNKNOWN).to_numpy(),
            "best_score": best_score.to_numpy(),
            # margin over the runner-up: low values flag ambiguous clusters
                        # margin over the runner-up: low values flag ambiguous clusters
            "margin": margin.to_numpy(),
            "runner_up": runner_up.to_numpy(),
            "ambiguous": ((margin < min_margin) & (best_score > min_score)).to_numpy(),
        }
    )
    for cell_type in means.columns:
        table[f"score: {cell_type}"] = means[cell_type].to_numpy()
    return table.sort_values("cluster", key=lambda s: s.astype(int)).reset_index(drop=True)

def unclaimed_cell_types(
    obs: pd.DataFrame, columns: dict[str, str], clusters: pd.DataFrame, min_fraction: float
) -> dict[str, int]:
    """Cell types that many cells individually match best, but that no cluster is labelled as.

    This catches a population being absorbed into a neighbouring cluster (e.g. CD8 T
    cells merged into an NK cluster). Per-cell matches are noisy (dropouts, shared
    markers), so this is a warning, not a failure.
    """
    to_type = {col: cell_type for cell_type, col in columns.items()}
    per_cell = obs[list(columns.values())].idxmax(axis=1).map(to_type)
    counts = per_cell.value_counts()
    claimed = set(clusters["cell_type"])
    return {
        str(cell_type): int(n)
        for cell_type, n in counts.items()
        if cell_type not in claimed and n / len(obs) >= min_fraction
    }

def run(ctx) -> None:
    params: AnnotateParams = ctx.params
    adata = io.read_h5ad(ctx.input_path("cluster", "clustered.h5ad"))

    columns = score_cell_types(adata, params.markers, params.random_state, ctx.log)
    if params.standardize_scores:
        standardize_scores(adata.obs, columns)
    clusters = label_clusters(adata.obs, columns, "leiden", params.min_score, params.min_margin)

    unclaimed = unclaimed_cell_types(
        adata.obs, columns, clusters, params.unclaimed_warn_fraction
    )
    for cell_type, n in unclaimed.items():
        ctx.log.warning(
            "cell type matched by many cells but assigned to no cluster",
            extra={"cell_type": cell_type, "n_cells_best_match": n},
        )

    mapping = dict(zip(clusters["cluster"], clusters["cell_type"], strict=True))
    adata.obs["cell_type"] = pd.Categorical(adata.obs["leiden"].astype(str).map(mapping))

    qc = io.read_parquet(ctx.input_path("qc", "qc_metrics.parquet")).set_index("barcode")
    cells = pd.DataFrame(
        {
            "barcode": adata.obs_names.astype(str),
            "leiden": adata.obs["leiden"].astype(str).to_numpy(),
            "cell_type": adata.obs["cell_type"].astype(str).to_numpy(),
            "annotation_ambiguous": adata.obs["leiden"].astype(str)
            .map(dict(zip(clusters["cluster"], clusters["ambiguous"], strict=True)))
            .to_numpy(dtype=bool),
        }
    )
    cells = cells.join(qc[["total_counts", "n_genes_by_counts", "pct_counts_mt"]], on="barcode")
    if "X_umap" in adata.obsm:
        cells["umap_1"] = adata.obsm["X_umap"][:, 0]
        cells["umap_2"] = adata.obsm["X_umap"][:, 1]

    io.write_h5ad(adata, ctx.output_dir / "annotated.h5ad")
    io.write_parquet(clusters, ctx.output_dir / "cluster_annotations.parquet")
    io.write_parquet(cells, ctx.output_dir / "cells.parquet")

    counts = adata.obs["cell_type"].value_counts()
    ctx.metrics.update(
        {
            "method": params.method,
            "standardize_scores": params.standardize_scores,
            "n_cell_types_scored": len(columns),
            "n_cell_types_assigned": int((counts > 0).sum()),
            "cell_type_counts": {str(k): int(v) for k, v in counts.items() if v > 0},
            "n_unknown_cells": int(counts.get(UNKNOWN, 0)),
            "min_cluster_margin": round(float(clusters["margin"].min()), 4),
            "n_ambiguous_clusters": int(clusters["ambiguous"].sum()),
            "unclaimed_cell_types": unclaimed,
        }
    )
