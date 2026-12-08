import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scrna_pipeline.config import QCParams
from scrna_pipeline.stages.qc import apply_cell_filters, compute_qc_metrics, filter_adata

from .conftest import N_BAD_CELLS


def _metrics(n_genes, counts, pct_mt):
    return pd.DataFrame(
        {
            "barcode": [f"C{i}-1" for i in range(len(n_genes))],
            "n_genes_by_counts": n_genes,
            "total_counts": counts,
            "pct_counts_mt": pct_mt,
        }
    )


def test_compute_qc_metrics_mito_fraction():
    # 2 cells x 3 genes; gene 3 is mitochondrial
    X = np.array([[8, 0, 2], [5, 5, 0]], dtype=np.float32)
    adata = AnnData(X)
    adata.var_names = ["GENEA", "GENEB", "MT-CO1"]
    m = compute_qc_metrics(adata, "MT-")
    assert m["total_counts"].tolist() == [10, 10]
    assert m["n_genes_by_counts"].tolist() == [2, 2]
    assert m["pct_counts_mt"].tolist() == pytest.approx([20.0, 0.0])


def test_mito_prefix_is_case_insensitive():
    adata = AnnData(np.array([[1, 1]], dtype=np.float32))
    adata.var_names = ["mt-Co1", "Actb"]  # mouse-style symbols
    m = compute_qc_metrics(adata, "MT-")
    assert m["pct_counts_mt"].iloc[0] == pytest.approx(50.0)


def test_each_rule_flags_the_right_cells():
    params = QCParams(min_genes=200, max_genes=2500, max_pct_mt=5.0, min_counts=500)
    m = apply_cell_filters(
        _metrics(
            n_genes=[100, 3000, 800, 800, 800],
            counts=[1000, 9000, 2000, 2000, 300],
            pct_mt=[1.0, 1.0, 12.0, 1.0, 1.0],
        ),
        params,
    )
    assert m["pass_min_genes"].tolist() == [False, True, True, True, True]
    assert m["pass_max_genes"].tolist() == [True, False, True, True, True]
    assert m["pass_max_pct_mt"].tolist() == [True, True, False, True, True]
    assert m["pass_min_counts"].tolist() == [True, True, True, True, False]
    assert m["passed_qc"].tolist() == [False, False, False, True, False]


def test_disabled_rules_pass_everything():
    params = QCParams(min_genes=0, max_genes=None, max_pct_mt=None)
    m = apply_cell_filters(_metrics([0, 10**6], [0, 10**7], [0.0, 99.0]), params)
    assert m["passed_qc"].all()


def test_boundaries_are_inclusive():
    params = QCParams(min_genes=200, max_genes=2500, max_pct_mt=5.0)
    m = apply_cell_filters(_metrics([200, 2500], [1000, 1000], [5.0, 5.0]), params)
    assert m["passed_qc"].all()


def test_invalid_threshold_combination_rejected():
    with pytest.raises(ValueError, match="max_genes"):
        QCParams(min_genes=500, max_genes=400)


def test_filter_removes_high_mito_cells_and_rare_genes(synthetic_adata):
    params = QCParams(min_genes=20, max_genes=1000, max_pct_mt=20.0, min_cells=3)
    adata = synthetic_adata.copy()
    adata.X[:, 0] = 0  # make one gene undetected everywhere -> removed by min_cells
    adata.X.eliminate_zeros()
    m = apply_cell_filters(compute_qc_metrics(adata, params.mito_prefix), params)
    filtered = filter_adata(adata, m, params)

    removed = set(adata.obs_names) - set(filtered.obs_names)
    assert removed == set(adata.obs_names[:N_BAD_CELLS])
    assert adata.var_names[0] not in filtered.var_names
    assert filtered.n_vars == adata.n_vars - 1

    
def _cells_with_planted_doublets(n_pops=4, cells=150, markers=30, n_doublets=30, seed=0):
    """Distinct synthetic populations plus doublets made by adding two cells from different ones.

    Scrublet needs clearly separated populations to model doublets. The shared
    pipeline fixture (3 populations, 8 markers each) is too subtle for that, so
    this test builds its own data.
    """
    import anndata as ad
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    n_genes = n_pops * markers + 200
    baseline = np.clip(rng.lognormal(-0.5, 1.0, n_genes), 0.05, 8.0)
    blocks = []
    for p in range(n_pops):
        rate = np.tile(baseline, (cells, 1))
        cols = slice(p * markers, (p + 1) * markers)
        rate[:, cols] = np.maximum(baseline[cols] * 8.0, 2.0)
        blocks.append(rng.poisson(rate))
    singlets = np.vstack(blocks).astype(np.float32)
    n = len(singlets)
    first = rng.integers(0, n, n_doublets)
    second = (first + cells * rng.integers(1, n_pops, n_doublets)) % n  # a different population
    doublets = singlets[first] + singlets[second]

    adata = ad.AnnData(sp.csr_matrix(np.vstack([singlets, doublets])))
    adata.obs_names = [f"S{i}-1" for i in range(n)] + [f"D{i}-1" for i in range(n_doublets)]
    adata.var_names = [f"GENE{i}" for i in range(n_genes)]
    return adata, n


def test_scrublet_flags_planted_doublets():
    from scrna_pipeline.stages.qc import score_doublets

    adata, n_singlets = _cells_with_planted_doublets()
    calls = score_doublets(adata, QCParams())["predicted_doublet"].to_numpy()

    caught = calls[n_singlets:].mean()
    false_alarms = calls[:n_singlets].mean()
    assert caught >= 0.9, f"only {caught:.0%} of planted doublets flagged"
    assert false_alarms <= 0.02, f"{false_alarms:.0%} of singlets flagged"


def test_doublet_rule_removes_flagged_cells():
    params = QCParams(min_genes=0, max_genes=None, max_pct_mt=None)
    m = _metrics([500, 500], [1000, 1000], [1.0, 1.0])
    m["predicted_doublet"] = [False, True]
    flagged = apply_cell_filters(m, params)
    assert flagged["pass_doublet"].tolist() == [True, False]
    assert flagged["passed_qc"].tolist() == [True, False]