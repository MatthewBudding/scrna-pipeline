"""Ingest: fetch raw 10x data into the raw layer, verify it, enforce the schema.

Outputs
-------
counts.h5ad       raw UMI count matrix (cells x genes), untouched values
genes.parquet     gene table (symbol, Ensembl ID)
barcodes.parquet  cell barcode table
"""

from __future__ import annotations

import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import scanpy as sc

from scrna_pipeline import __version__, io
from scrna_pipeline.config import SourceConfig
from scrna_pipeline.validation.schemas import barcode_table, gene_table, validate_raw_counts

# Some data hosts (10x Genomics' CDN among them) reject Python's default
# "Python-urllib/x.y" user agent with HTTP 403, so identify the client explicitly.
USER_AGENT = f"scrna-pipeline/{__version__} (+https://github.com/MatthewBudding/scrna-pipeline)"


class ChecksumMismatch(RuntimeError):
    pass


def _download_cache(data_root: Path, dataset: str) -> Path:
    path = Path(data_root) / "raw" / dataset / "_downloads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def fetch_source(source: SourceConfig, data_root: Path, dataset: str, log) -> tuple[Path, str]:
    """Return a local path to the source and its SHA-256, downloading if remote.

    Downloads are cached (immutably) under ``raw/<dataset>/_downloads``. The
    checksum is verified against the config whenever one is declared.
    """
    if source.is_remote:
        filename = source.uri.rstrip("/").rsplit("/", 1)[-1]
        local = _download_cache(data_root, dataset) / filename
        if not local.exists():
            log.info("downloading source", extra={"uri": source.uri})
            part = local.with_suffix(local.suffix + ".part")
            request = urllib.request.Request(source.uri, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as resp, open(part, "wb") as fh:
                shutil.copyfileobj(resp, fh)
            part.replace(local)
        else:
            log.info("using cached download", extra={"path": str(local)})
    else:
        local = Path(source.uri).expanduser()
        if not local.exists():
            raise FileNotFoundError(f"source not found: {local}")

    digest = io.sha256_file(local) if local.is_file() else None
    if source.sha256 and digest != source.sha256:
        raise ChecksumMismatch(
            f"checksum mismatch for {source.uri}: expected {source.sha256}, got {digest}"
        )
    if not source.sha256:
        log.warning("no sha256 declared for source; provenance is weaker", extra={"sha256": digest})
    return local, digest


def _read_10x_mtx(matrix_dir: Path, var_names: str):
    adata = sc.read_10x_mtx(matrix_dir, var_names=var_names, make_unique=True, cache=False)
    # Normalise var columns so both identifiers are always present.
    if var_names == "gene_symbols":
        adata.var["gene_symbols"] = adata.var_names.astype(str)
    else:
        adata.var["gene_ids"] = adata.var_names.astype(str)
    adata.var.index.name = None
    adata.obs.index.name = None
    return adata


def run(ctx) -> None:
    cfg, params, log = ctx.cfg, ctx.params, ctx.log
    source = cfg.dataset.source

    local, digest = fetch_source(source, cfg.paths.data_root, cfg.dataset.name, log)

    with tempfile.TemporaryDirectory(dir=ctx.output_dir.parent) as scratch:
        if source.format == "10x_mtx_tar":
            with tarfile.open(local) as tar:
                tar.extractall(scratch, filter="data")  # rejects path traversal / links out
            matrix_dir = Path(scratch) / source.matrix_subdir
        else:  # 10x_mtx_dir
            matrix_dir = local / source.matrix_subdir
        if not matrix_dir.is_dir():
            raise FileNotFoundError(f"matrix directory not found in source: {source.matrix_subdir}")
        adata = _read_10x_mtx(matrix_dir, params.var_names)

    validate_raw_counts(adata)

    adata.uns["provenance"] = {
        "dataset": cfg.dataset.name,
        "source_uri": source.uri,
        "source_sha256": digest,
        "format": source.format,
    }
    io.write_h5ad(adata, ctx.output_dir / "counts.h5ad")
    io.write_parquet(gene_table(adata), ctx.output_dir / "genes.parquet")
    io.write_parquet(barcode_table(adata), ctx.output_dir / "barcodes.parquet")

    ctx.metrics.update(
        {
            "source_uri": source.uri,
            "source_sha256": digest,
            "n_cells": int(adata.n_obs),
            "n_genes": int(adata.n_vars),
            "nnz": int(adata.X.nnz) if hasattr(adata.X, "nnz") else None,
            "total_umis": int(adata.X.sum()),
        }
    )
