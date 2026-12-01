import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scrna_pipeline.validation.schemas import (
    SchemaViolation,
    validate_qc_metrics,
    validate_raw_counts,
)


def test_valid_counts_pass(synthetic_adata):
    validate_raw_counts(synthetic_adata)


def test_duplicate_barcodes_fail(synthetic_adata):
    names = list(synthetic_adata.obs_names)
    names[1] = names[0]
    synthetic_adata.obs_names = names
    with pytest.raises(SchemaViolation, match="barcode"):
        validate_raw_counts(synthetic_adata)


def test_malformed_barcode_fails(synthetic_adata):
    names = list(synthetic_adata.obs_names)
    names[0] = "not-a-barcode"
    synthetic_adata.obs_names = names
    with pytest.raises(SchemaViolation, match="barcode"):
        validate_raw_counts(synthetic_adata)


def test_duplicate_gene_ids_fail(synthetic_adata):
    ids = list(synthetic_adata.var["gene_ids"])
    ids[1] = ids[0]
    synthetic_adata.var["gene_ids"] = ids
    with pytest.raises(SchemaViolation, match="gene"):
        validate_raw_counts(synthetic_adata)


def test_negative_counts_fail(synthetic_adata):
    X = synthetic_adata.X.toarray()
    X[0, 0] = -1
    synthetic_adata.X = sp.csr_matrix(X)
    with pytest.raises(SchemaViolation, match="negative"):
        validate_raw_counts(synthetic_adata)


def test_non_integer_counts_fail(synthetic_adata):
    """Already-normalized data passed off as raw counts must be rejected."""
    X = synthetic_adata.X.toarray()
    synthetic_adata.X = sp.csr_matrix(np.log1p(X))
    with pytest.raises(SchemaViolation, match="non-integer"):
        validate_raw_counts(synthetic_adata)


def test_nan_counts_fail(synthetic_adata):
    X = synthetic_adata.X.toarray()
    X[0, 0] = np.nan
    synthetic_adata.X = X
    with pytest.raises(SchemaViolation, match="NaN"):
        validate_raw_counts(synthetic_adata)


def test_empty_matrix_fails(synthetic_adata):
    with pytest.raises(SchemaViolation, match="empty"):
        validate_raw_counts(synthetic_adata[:0].copy())


def _qc_frame(**overrides):
    df = pd.DataFrame(
        {
            "barcode": ["AAAA-1", "CCCC-1"],
            "total_counts": [1000.0, 2000.0],
            "n_genes_by_counts": [300, 500],
            "pct_counts_mt": [2.5, 4.0],
            "passed_qc": [True, True],
        }
    )
    for col, values in overrides.items():
        df[col] = values
    return df


def test_qc_metrics_valid():
    validate_qc_metrics(_qc_frame())


@pytest.mark.parametrize(
    "overrides",
    [
        {"pct_counts_mt": [2.5, 101.0]},
        {"total_counts": [-1.0, 2000.0]},
        {"barcode": ["AAAA-1", "AAAA-1"]},
    ],
    ids=["pct_mt_over_100", "negative_counts", "duplicate_barcode"],
)
def test_qc_metrics_invalid(overrides):
    with pytest.raises(SchemaViolation):
        validate_qc_metrics(_qc_frame(**overrides))
