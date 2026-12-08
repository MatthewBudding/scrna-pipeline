"""Run metadata and provenance."""

from __future__ import annotations

import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from scrna_pipeline import __version__

TRACKED_PACKAGES = (
    "scanpy",
    "anndata",
    "numpy",
    "pandas",
    "scipy",
    "pyarrow",
    "pandera",
    "pydantic",
    "leidenalg",
    "igraph",
)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def git_commit() -> str | None:
    """Current commit of the pipeline code, if it is running from a git checkout."""
    try:
        here = Path(__file__).resolve().parent
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=here, stderr=subprocess.DEVNULL, timeout=5
            )
            .decode()
            .strip()
        )
    except (OSError, subprocess.SubprocessError):
        return None

def git_dirty() -> bool | None:
    """True if the checkout has uncommitted changes (None if not running from git)."""
    try:
        here = Path(__file__).resolve().parent
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=here, stderr=subprocess.DEVNULL, timeout=5
        )
        return bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        return None

    
def environment_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pipeline_version": __version__,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "packages": package_versions(),
    }
