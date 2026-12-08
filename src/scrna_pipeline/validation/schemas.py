"""Pandera schemas and structural checks for pipeline artifacts.

These are *schema* checks (shape, types, identifiers, value domains) and run
on every artifact. Distribution-drift gates (Great Expectations) are layered
on top separately, in ``validation/expectations.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa
import scipy.sparse as sp
from anndata import AnnData
from pandera.typing import Series

BARCODE_PATTERN = r"^[ACGTN]+(-\d+)?$"


class SchemaViolation(ValueError):
    """Raised when an artifact does not match its declared schema."""


class GeneSchema(pa.DataFrameModel):
    """One row per gene (AnnData ``var``) in the raw count matrix."""

    gene_symbol: Series[str] = pa.Field(nullable=False, str_length={"min_value": 1})
    gene_id: Series[str] = pa.Field(nullable=False, unique=True, str_length={"min_value": 1})

    class Config:
        strict = False
        coerce = True


class BarcodeSchema(pa.DataFrameModel):
    """One row per cell barcode (AnnData ``obs``) in the raw count matrix."""

    barcode: Series[str] = pa.Field(nullable=False, unique=True, str_matches=BARCODE_PATTERN)

    class Config:
        strict = False
        coerce = True


class QCMetricsSchema(pa.DataFrameModel):
    """Per-cell QC metrics emitted by the QC stage."""

    barcode: Series[str] = pa.Field(nullable=False, unique=True)
    total_counts: Series[float] = pa.Field(ge=0)
    n_genes_by_counts: Series[int] = pa.Field(ge=0)
    pct_counts_mt: Series[float] = pa.Field(ge=0, le=100)
    passed_qc: Series[bool]

    class Config:
        strict = False
        coerce = True


def _raise(name: str, err: Exception) -> None:
    raise SchemaViolation(f"{name} failed schema validation:\n{err}") from err


def gene_table(adata: AnnData) -> pd.DataFrame:
    var = adata.var
    return pd.DataFrame(
        {
            "gene_symbol": var["gene_symbols"].astype(str).to_numpy()
            if "gene_symbols" in var
            else adata.var_names.astype(str),
            "gene_id": var["gene_ids"].astype(str).to_numpy()
            if "gene_ids" in var
            else adata.var_names.astype(str),
        }
    )


def barcode_table(adata: AnnData) -> pd.DataFrame:
    return pd.DataFrame({"barcode": adata.obs_names.astype(str)})


def validate_raw_counts(adata: AnnData) -> None:
    """Structural contract for an ingested count matrix.

    * non-empty, unique barcodes in 10x format, unique gene IDs
    * counts are finite, non-negative and integer-valued (raw UMIs, not
      already-normalized data, which is a common silent mistake)
    """
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise SchemaViolation(f"count matrix is empty: shape={adata.shape}")

    try:
        GeneSchema.validate(gene_table(adata), lazy=True)
    except pa.errors.SchemaErrors as err:
        _raise("gene table", err)
    try:
        BarcodeSchema.validate(barcode_table(adata), lazy=True)
    except pa.errors.SchemaErrors as err:
        _raise("barcode table", err)

    values = adata.X.data if sp.issparse(adata.X) else np.asarray(adata.X).ravel()
    if values.size:
        if not np.all(np.isfinite(values)):
            raise SchemaViolation("count matrix contains NaN or infinite values")
        if values.min() < 0:
            raise SchemaViolation("count matrix contains negative values")
        if not np.all(np.equal(np.mod(values, 1), 0)):
            raise SchemaViolation(
                "count matrix contains non-integer values; expected raw UMI counts"
            )


def validate_qc_metrics(df: pd.DataFrame) -> pd.DataFrame:
    try:
        return QCMetricsSchema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        _raise("QC metrics", err)
        raise  # unreachable; keeps type-checkers happy
