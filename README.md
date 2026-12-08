# scrna-pipeline

**A reproducible, config-driven scRNA-seq pipeline that takes raw 10x Genomics counts all the way to annotated cell types.** Each stage can run on its own, is idempotent, and writes versioned artifacts with full provenance.

Most single-cell analysis lives in one-off notebooks. This project treats it as a data-engineering problem instead:

- discrete stages with explicit contracts
- content-addressed artifacts in a medallion (raw → clean → curated) layout
- schema validation at stage boundaries
- structured logs and run metadata, so every result can be traced back to its source bytes and parameters

> **Status:** Week 1 (single-sample happy path) is complete. Orchestration (Airflow + Docker), distribution-drift DQ gates, multi-sample batch correction and GCS storage are next. See [Roadmap](#roadmap).

## Architecture

```
  RAW 10x ──► INGEST ──► QC ──► NORMALIZE ──► CLUSTER ──► ANNOTATE ──► REPORT
              schema +   metrics,  log1p, HVG,  PCA, kNN,   marker-gene  markdown +
              checksum   filters,  scaling      Leiden,     scoring per  plots +
                         schema                 UMAP        cluster      run summary
             └─ raw ──┘ └──────── clean ───────┘ └──────────── curated ────────────┘
```

| Stage | Reads | Writes |
|---|---|---|
| `ingest` | source URL / path | `counts.h5ad`, `genes.parquet`, `barcodes.parquet` |
| `qc` | `counts.h5ad` | `filtered.h5ad`, `qc_metrics.parquet` (every input cell + per-rule pass flags) |
| `normalize` | `filtered.h5ad` | `normalized.h5ad`, `hvg.parquet` |
| `cluster` | `normalized.h5ad` | `clustered.h5ad`, `embeddings.parquet` |
| `annotate` | `clustered.h5ad`, `qc_metrics.parquet` | `annotated.h5ad`, `cluster_annotations.parquet`, `cells.parquet` |
| `report` | all upstream manifests and tables | `report.md`, `qc_distributions.png`, `umap_cell_types.png`, `run_summary.parquet` |

### Artifact layout and versioning

```
data/<layer>/<dataset>/<stage>/v=<version>/
    <outputs>
    manifest.json   # params, upstream versions, metrics, output SHA-256s, package versions, git commit
    _SUCCESS        # written last; anything without it is treated as absent
data/<layer>/<dataset>/<stage>/_LATEST
data/runs/<dataset>/<run_id>.json   # one record per invocation: which stages ran or were skipped
```

A stage's `version` is a hash of four things: its parameters, its upstream stage's version, the pipeline code version, and (for ingest) the source URI and checksum. Several properties follow from this:

- **Idempotent and resumable.** Re-running with the same config targets the same directories, so completed stages are skipped. After a failure, rerunning picks up where it stopped.
- **History is never clobbered.** Change `qc.max_pct_mt` and you get a new `qc` version, plus new versions for everything downstream. The old artifacts stay put, and `ingest` is reused.
- **Atomic writes.** Outputs go to a temporary sibling directory, which is renamed into place only after the stage *and* its manifest succeed. A crash never leaves a half-written artifact that looks valid.
- **Fail-fast on missing inputs.** A stage refuses to run if any upstream artifact is missing or incomplete.

### Data contracts

- **Ingest:** verifies the source SHA-256 against the config. Enforces a Pandera schema on the matrix: unique 10x-format barcodes, unique gene IDs, and finite, non-negative, *integer* counts. That last check catches already-normalized data being passed off as raw.
- **QC:** the per-cell metrics table is validated against a schema (e.g. `0 ≤ pct_counts_mt ≤ 100`, unique barcodes).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

```bash
scrna-pipeline run --dataset config/datasets/pbmc3k.yaml
```

That one command downloads PBMC 3k, verifies its checksum, runs all six stages, and writes the report to `reports/pbmc3k/v=<version>/report.md`. Run it again and every stage is skipped.

```bash
scrna-pipeline plan --dataset config/datasets/pbmc3k.yaml          # versions + done/pending per stage
scrna-pipeline run  --dataset config/datasets/pbmc3k.yaml --stages qc,normalize
scrna-pipeline run  --dataset config/datasets/pbmc3k.yaml --force  # recompute everything
pytest                                                              # unit + end-to-end smoke tests
```

Logs are JSON lines on stderr. Each line carries `dataset`, `stage`, `version` and (for `run`) `run_id`.

### Adding a dataset

Create `config/datasets/<name>.yaml` with:

- a source URI
- its SHA-256
- its format (`10x_mtx_tar` or `10x_mtx_dir`)
- any per-stage parameter overrides, including the marker genes used for annotation

No code changes are needed. Every stage parameter and its default lives in `config/pipeline.yaml`. Both files are validated with Pydantic, so a misspelled parameter fails at load time.

## Results: PBMC 3k

A full run takes between about 20 seconds and 1 minute depending on the machine; clustering and UMAP take most of it. QC keeps **2,638 of 2,700 cells**, the same count the reference Scanpy tutorial gets with the same thresholds.

Annotation recovers the nine canonical PBMC populations. The counts below come from a Linux run; see [Reproducibility](#reproducibility) for how they shift on other platforms.

| Cell type | Cells | Cell type | Cells |
|---|---|---|---|
| Naive CD4 T | 583 | FCGR3A+ Mono | 210 |
| Memory CD4 T | 581 | NK | 150 |
| CD14+ Mono | 427 | DC | 36 |
| B | 341 | Platelet | 15 |
| CD8 T | 295 | | |

![UMAP by cell type](docs/img/pbmc3k_umap_cell_types.png)
![QC distributions](docs/img/pbmc3k_qc_distributions.png)

### Reproducibility

All stochastic steps (PCA, neighbours, Leiden, UMAP, gene-score control sets) are seeded from config. How far that gets you depends on whether the environment changes:

- **Same environment:** force-recomputing `cluster` → `annotate` gives identical cluster labels and bit-identical UMAP coordinates.
- **Different package or Python versions, same OS:** Linux runs with Scanpy 1.13.0 / anndata 0.13.4 / Python 3.13 and with Scanpy 1.12.6 / anndata 0.13.5 / Python 3.12 gave identical cell-type counts.
- **Different OS:** a Windows run matched exactly through QC and normalization, and on the well-separated populations (B, DC, Platelet). Borders between populations that form a biological continuum moved, by up to about 70 cells:

  | Cell type | Linux | Windows |
  |---|---|---|
  | Naive CD4 T | 583 | 511 |
  | Memory CD4 T | 581 | 644 |
  | CD8 T | 295 | 308 |
  | NK | 150 | 146 |
  | CD14+ Mono | 427 | 413 |
  | FCGR3A+ Mono | 210 | 224 |

  The cause is platform-level floating-point differences in the numerical libraries. Those shift the nearest-neighbour graph slightly, and Leiden then draws ambiguous borders differently. In both runs, the clusters with the lowest annotation `margin` sit on exactly those borders.

**Consequence for artifact versions:** a version ID is a hash of inputs (config, upstream version, code version), not of the computing environment. The same `cluster` version ID can therefore hold different contents on different platforms. Each `manifest.json` records output checksums and package versions, so a divergence like this can be detected. Preventing it means running in one pinned environment: the Docker image planned for Week 2 is meant to be the reference environment for published results.

**A finding worth noting:** the first annotation pass used the two-gene marker sets from the Seurat tutorial and took a plain argmax of `score_genes` scores. That mislabelled cytotoxic CD8 T cells as NK. Raw gene-set scores aren't comparable across cell types: NK markers (GNLY, NKG7) are expressed so highly that they win any argmax, and CD8 effector cells express NKG7 too. Two changes fixed it:

- z-scoring each cell type's score across cells before comparing (`annotate.standardize_scores`)
- more discriminating marker sets (see `config/datasets/pbmc3k.yaml`)

Each cluster's label margin is reported, so ambiguous calls stay visible.

## Repository layout

```
config/            pipeline defaults + per-dataset configs
src/scrna_pipeline/
  config.py        typed config loading (Pydantic)
  io.py            versioning, medallion paths, atomic writes, file helpers
  runner.py        skip-if-done, upstream checks, manifests
  cli.py           `scrna-pipeline run | plan`
  stages/          ingest, qc, normalize, cluster, annotate, report
  validation/      Pandera schemas (drift gates to follow)
  utils/           structured logging, environment / provenance metadata
tests/             schema, QC, IO unit tests + end-to-end smoke test on synthetic data
```

## Roadmap

- [x] **Week 1:** single-sample happy path, versioned artifacts, schemas, CLI, tests
- [ ] **Week 2:** Airflow DAG (one task per stage, retries), Dockerfile, docker-compose
- [ ] **Week 3:** Great Expectations distribution-drift gates, fail-fast demo on corrupted input, CI
- [ ] **Week 4:** multi-sample ingestion, Harmony/scVI batch correction, GCS artifact storage

## How this was built

This is an AI-assisted project. I (Matthew Budding) wrote the specification and made the design decisions: stage boundaries, artifact and versioning strategy, which data-quality checks to enforce, and QC thresholds. I worked with Claude Code (Anthropic) to scaffold and implement the code and tests. I then reviewed, ran and adjusted the code. Commits co-authored with Claude carry a `Co-Authored-By` trailer, so the git history shows the split.
