import hashlib

import pytest

from scrna_pipeline import io


def _with(cfg, stage: str, **changes):
    """Copy of cfg with one stage's params changed (configs are frozen)."""
    params = cfg.params.model_copy(
        update={stage: getattr(cfg.params, stage).model_copy(update=changes)}
    )
    return cfg.model_copy(update={"params": params})


def test_versions_are_deterministic(cfg):
    assert io.plan_versions(cfg) == io.plan_versions(cfg)
    assert len(set(io.plan_versions(cfg).values())) == len(io.STAGE_ORDER)


def test_param_change_versions_stage_and_downstream_only(cfg):
    before = io.plan_versions(cfg)
    after = io.plan_versions(_with(cfg, "qc", max_pct_mt=10.0))
    assert after["ingest"] == before["ingest"]
    for stage in ("qc", "normalize", "cluster", "annotate", "report"):
        assert after[stage] != before[stage], stage


def test_source_change_versions_everything(cfg):
    source = cfg.dataset.source.model_copy(update={"sha256": "a" * 64})
    changed = cfg.model_copy(update={"dataset": cfg.dataset.model_copy(update={"source": source})})
    before, after = io.plan_versions(cfg), io.plan_versions(changed)
    assert all(before[s] != after[s] for s in io.STAGE_ORDER)


def test_artifact_paths_follow_medallion_layout(cfg):
    versions = io.plan_versions(cfg)
    for stage, layer in io.LAYER_FOR_STAGE.items():
        ref = io.artifact_ref(cfg, stage, versions)
        assert ref.path.parts[-4:] == (layer, "synthetic", stage, f"v={versions[stage]}")


def test_staging_dir_success_moves_into_place(tmp_path):
    final = tmp_path / "artifact"
    with io.staging_dir(final) as tmp:
        (tmp / "out.txt").write_text("hello")
        assert not final.exists()
    assert (final / "out.txt").read_text() == "hello"
    assert [p.name for p in tmp_path.iterdir()] == ["artifact"]


def test_staging_dir_failure_leaves_nothing(tmp_path):
    final = tmp_path / "artifact"
    with pytest.raises(RuntimeError), io.staging_dir(final) as tmp:
        (tmp / "partial.txt").write_text("half-written")
        raise RuntimeError("boom")
    assert not final.exists()
    assert list(tmp_path.iterdir()) == []


def test_staging_dir_failure_preserves_existing_artifact(tmp_path):
    final = tmp_path / "artifact"
    final.mkdir()
    (final / "good.txt").write_text("v1")
    with pytest.raises(RuntimeError), io.staging_dir(final, overwrite=True):
        raise RuntimeError("boom")
    assert (final / "good.txt").read_text() == "v1"


def test_staging_dir_refuses_to_clobber_without_overwrite(tmp_path):
    final = tmp_path / "artifact"
    final.mkdir()
    with pytest.raises(FileExistsError), io.staging_dir(final):
        pass


def test_staging_dir_overwrite_replaces(tmp_path):
    final = tmp_path / "artifact"
    final.mkdir()
    (final / "old.txt").write_text("old")
    with io.staging_dir(final, overwrite=True) as tmp:
        (tmp / "new.txt").write_text("new")
    assert sorted(p.name for p in final.iterdir()) == ["new.txt"]
    assert [p.name for p in tmp_path.iterdir()] == ["artifact"]


def test_sha256_file(tmp_path):
    f = tmp_path / "blob.bin"
    f.write_bytes(b"x" * 3_000_000)
    assert io.sha256_file(f, chunk_size=1024) == hashlib.sha256(b"x" * 3_000_000).hexdigest()


def test_latest_pointer_round_trip(cfg):
    ref = io.artifact_ref(cfg, "qc")
    ref.path.mkdir(parents=True)
    io.update_latest(ref)
    assert io.read_latest(cfg.paths.data_root, "synthetic", "qc") == ref.version
    assert io.read_latest(cfg.paths.data_root, "synthetic", "cluster") is None


def test_parquet_round_trip(tmp_path):
    import pandas as pd

    df = pd.DataFrame({"barcode": ["AAAC-1", "GGTT-1"], "n": [1, 2], "ok": [True, False]})
    path = io.write_parquet(df, tmp_path / "t.parquet")
    pd.testing.assert_frame_equal(io.read_parquet(path), df)
