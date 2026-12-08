import subprocess

import pytest

from scrna_pipeline.utils import metadata


@pytest.mark.parametrize(
    ("git_output", "expected"),
    [(b" M src/scrna_pipeline/stages/qc.py\n", True), (b"", False)],
    ids=["modified", "clean"],
)
def test_git_dirty_reads_git_status(monkeypatch, git_output, expected):
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: git_output)
    assert metadata.git_dirty() is expected


def test_git_dirty_outside_git_is_none(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git not installed")

    monkeypatch.setattr(subprocess, "check_output", no_git)
    assert metadata.git_dirty() is None


def test_environment_info_records_dirty_flag():
    assert "git_dirty" in metadata.environment_info()