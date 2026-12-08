"""End-to-end smoke tests on the synthetic dataset."""

import json

import pandas as pd
import pytest

from scrna_pipeline import io
from scrna_pipeline.cli import main
from scrna_pipeline.runner import MissingUpstreamError, run_pipeline, run_stage
from scrna_pipeline.stages.ingest import ChecksumMismatch

from .conftest import CELLS_PER_POP, N_BAD_CELLS, PIPELINE_CONFIG, POPULATIONS


def test_full_pipeline_then_idempotent_rerun(cfg):
    first = run_pipeline(cfg)
    assert [r.status for r in first] == ["executed"] * len(io.STAGE_ORDER)
    for r in first:
        assert r.ref.is_complete
        manifest = r.ref.manifest()
        assert manifest["version"] == r.ref.version
        assert all(len(o["sha256"]) == 64 for o in manifest["outputs"])

    second = run_pipeline(cfg)
    assert [r.status for r in second] == ["skipped"] * len(io.STAGE_ORDER)
    assert [r.ref.version for r in second] == [r.ref.version for r in first]


def test_pipeline_outputs_and_biology(cfg, synthetic_counts):
    results = {r.ref.stage: r.ref for r in run_pipeline(cfg)}

    qc = io.read_parquet(results["qc"].path / "qc_metrics.parquet")
    assert len(qc) == CELLS_PER_POP * len(POPULATIONS)
    assert (~qc["passed_qc"]).sum() == N_BAD_CELLS

    cells = io.read_parquet(results["annotate"].path / "cells.parquet")
    assert len(cells) == len(qc) - N_BAD_CELLS
    # The populations are well separated, so annotation should recover ground truth exactly.
    _, _, barcodes, truth = synthetic_counts
    expected = cells["barcode"].map(dict(zip(barcodes, truth, strict=True)))
    assert (cells["cell_type"] == expected).all()
    assert cells["leiden"].nunique() >= len(POPULATIONS)

    summary = io.read_parquet(results["report"].path / "run_summary.parquet")
    assert summary.loc[0, "n_cells_qc"] == len(cells)
    report = (results["report"].path / "report.md").read_text()
    assert "synthetic" in report and "Provenance" in report
    published = cfg.paths.reports_root / "synthetic" / f"v={results['report'].version}"
    assert (published / "report.md").is_file()
    assert (published / "umap_cell_types.png").is_file()


def test_param_change_reuses_upstream_and_keeps_history(cfg):
    original = {r.ref.stage: r for r in run_pipeline(cfg)}
    params = cfg.params.model_copy(
        update={"cluster": cfg.params.cluster.model_copy(update={"resolution": 0.5})}
    )
    changed = {r.ref.stage: r for r in run_pipeline(cfg.model_copy(update={"params": params}))}

    for stage in ("ingest", "qc", "normalize"):
        assert changed[stage].status == "skipped"
    for stage in ("cluster", "annotate", "report"):
        assert changed[stage].status == "executed"
        assert original[stage].ref.path.is_dir()  # old version not clobbered
        assert changed[stage].ref.path != original[stage].ref.path


def test_stage_refuses_to_run_without_upstream(cfg):
    with pytest.raises(MissingUpstreamError, match="ingest"):
        run_stage(cfg, "qc")


def test_incomplete_upstream_is_not_trusted(cfg):
    run_stage(cfg, "ingest")
    (io.artifact_ref(cfg, "ingest").path / io.SUCCESS_MARKER).unlink()
    with pytest.raises(MissingUpstreamError):
        run_stage(cfg, "qc")


def test_checksum_mismatch_fails_ingest(cfg):
    bad = cfg.dataset.source.model_copy(update={"sha256": "0" * 64})
    bad_cfg = cfg.model_copy(update={"dataset": cfg.dataset.model_copy(update={"source": bad})})
    with pytest.raises(ChecksumMismatch):
        run_stage(bad_cfg, "ingest")
    assert not io.artifact_ref(bad_cfg, "ingest").path.exists()


def test_cli_run_writes_run_record(dataset_config, cfg, capsys):
    rc = main(
        [
            "run",
            "--config",
            str(PIPELINE_CONFIG),
            "--dataset",
            str(dataset_config),
            "--stages",
            "ingest,qc",
        ]
    )
    assert rc == 0
    records = list((cfg.paths.data_root / "runs" / "synthetic").glob("*.json"))
    assert len(records) == 1
    record = json.loads(records[0].read_text())
    assert record["status"] == "success"
    assert [s["stage"] for s in record["stages"]] == ["ingest", "qc"]


def test_cli_failure_returns_nonzero_and_records_error(dataset_config, cfg):
    rc = main(
        [
            "run",
            "--config",
            str(PIPELINE_CONFIG),
            "--dataset",
            str(dataset_config),
            "--stages",
            "normalize",
        ]
    )
    assert rc == 1
    record = json.loads(
        next((cfg.paths.data_root / "runs" / "synthetic").glob("*.json")).read_text()
    )
    assert record["status"] == "failed"
    assert "MissingUpstreamError" in record["error"]


def test_cli_plan(dataset_config, capsys):
    assert main(["plan", "--config", str(PIPELINE_CONFIG), "--dataset", str(dataset_config)]) == 0
    out = capsys.readouterr().out
    assert all(stage in out for stage in io.STAGE_ORDER)
    assert "pending" in out


def test_annotation_unknown_below_min_score():
    from scrna_pipeline.stages.annotate import UNKNOWN, label_clusters

    obs = pd.DataFrame(
        {
            "leiden": ["0", "0", "1", "1"],
            "s_a": [2.0, 2.0, -1.0, -1.0],
            "s_b": [0.0, 0.0, -2.0, -2.0],
        }
    )
    table = label_clusters(obs, {"A": "s_a", "B": "s_b"}, "leiden", min_score=0.0)
    assert table["cell_type"].tolist() == ["A", UNKNOWN]
    assert table["margin"].tolist() == pytest.approx([2.0, 1.0])


def test_remote_download_sends_user_agent(tmp_path, synthetic_source, monkeypatch):
    """Regression: 10x's CDN returns 403 to Python's default urllib user agent."""
    import io as stdlib_io
    import logging
    import urllib.request

    from scrna_pipeline.config import SourceConfig
    from scrna_pipeline.stages import ingest

    seen = {}

    def fake_urlopen(request, timeout):
        seen["user_agent"] = request.get_header("User-agent")
        return stdlib_io.BytesIO(synthetic_source.read_bytes())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    source = SourceConfig(uri="https://example.org/data/synthetic.tar.gz", format="10x_mtx_tar")
    local, _ = ingest.fetch_source(
        source, tmp_path / "data", "synthetic", logging.LoggerAdapter(logging.getLogger("t"), {})
    )

    assert seen["user_agent"].startswith("scrna-pipeline/")
    assert local.read_bytes() == synthetic_source.read_bytes()

def test_low_margin_clusters_flagged_ambiguous():
    from scrna_pipeline.stages.annotate import label_clusters

    # cluster 0: A clearly wins; cluster 1: A beats B by only 0.1
    obs = pd.DataFrame(
        {"leiden": ["0", "0", "1", "1"], "s_a": [2.0, 2.0, 1.0, 1.0], "s_b": [0.0, 0.0, 0.9, 0.9]}
    )
    table = label_clusters(obs, {"A": "s_a", "B": "s_b"}, "leiden", min_score=0.0, min_margin=0.5)
    assert table["cell_type"].tolist() == ["A", "A"]  # best guess is kept
    assert table["ambiguous"].tolist() == [False, True]
    assert table["runner_up"].tolist() == ["B", "B"]

def test_unclaimed_cell_type_detected():
    from scrna_pipeline.stages.annotate import label_clusters, unclaimed_cell_types

    # One cluster of 10 cells: 6 look like A, 4 look like B. The cluster is labelled A,
    # so B (40% of cells) has been absorbed and should be reported.
    obs = pd.DataFrame(
        {
            "leiden": ["0"] * 10,
            "s_a": [2.0] * 6 + [0.0] * 4,
            "s_b": [0.0] * 6 + [1.0] * 4,
        }
    )
    columns = {"A": "s_a", "B": "s_b"}
    clusters = label_clusters(obs, columns, "leiden", min_score=0.0)
    assert clusters["cell_type"].tolist() == ["A"]

    assert unclaimed_cell_types(obs, columns, clusters, min_fraction=0.3) == {"B": 4}
    assert unclaimed_cell_types(obs, columns, clusters, min_fraction=0.5) == {}


def test_annotation_without_standardized_scores(cfg, synthetic_counts):
    """The non-default path: annotate must still run and label correctly with raw scores."""
    annotate = cfg.params.annotate.model_copy(update={"standardize_scores": False})
    raw_cfg = cfg.model_copy(
        update={"params": cfg.params.model_copy(update={"annotate": annotate})}
    )
    results = {
        r.ref.stage: r.ref
        for r in run_pipeline(raw_cfg, ["ingest", "qc", "normalize", "cluster", "annotate"])
    }

    assert results["annotate"].manifest()["metrics"]["standardize_scores"] is False
    cells = io.read_parquet(results["annotate"].path / "cells.parquet")
    _, _, barcodes, truth = synthetic_counts
    expected = cells["barcode"].map(dict(zip(barcodes, truth, strict=True)))
    assert (cells["cell_type"] == expected).all()