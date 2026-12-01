"""Stage execution: skip-if-done, atomic outputs, manifests.

Stages themselves are plain functions ``run(ctx) -> None`` that read inputs
from ``ctx.inputs`` and write files into ``ctx.output_dir``. Everything that
makes them *safe to orchestrate* lives here, once:

* **Idempotent**: if the target version already has ``_SUCCESS`` the stage is
  skipped (unless ``force``), so Airflow retries and re-runs are cheap.
* **Atomic**: outputs are written to a staging directory and renamed into
  place only after the stage and its manifest succeed.
* **Fail-fast on missing upstream**: a stage never runs against an upstream
  artifact that is missing or incomplete.
* **Provenance**: every artifact gets a ``manifest.json`` with params,
  upstream versions, metrics, output checksums and environment info.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scrna_pipeline import io
from scrna_pipeline.config import PipelineConfig
from scrna_pipeline.utils.logging import get_logger
from scrna_pipeline.utils.metadata import environment_info, utcnow


class MissingUpstreamError(RuntimeError):
    """An upstream artifact required by a stage does not exist or is incomplete."""


@dataclass
class StageContext:
    cfg: PipelineConfig
    stage: str
    version: str
    output_dir: Path
    inputs: dict[str, io.ArtifactRef]
    log: Any
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def params(self) -> Any:
        return getattr(self.cfg.params, self.stage)

    def input_path(self, stage: str, filename: str) -> Path:
        return self.inputs[stage].path / filename


@dataclass(frozen=True)
class StageResult:
    ref: io.ArtifactRef
    status: str  # "executed" | "skipped"
    duration_s: float


StageFn = Callable[[StageContext], None]


def _registry() -> dict[str, StageFn]:
    # Imported lazily so `import scrna_pipeline.runner` stays cheap.
    from scrna_pipeline.stages import annotate, cluster, ingest, normalize, qc, report

    return {
        "ingest": ingest.run,
        "qc": qc.run,
        "normalize": normalize.run,
        "cluster": cluster.run,
        "annotate": annotate.run,
        "report": report.run,
    }


def run_stage(cfg: PipelineConfig, stage: str, force: bool = False) -> StageResult:
    if stage not in io.STAGE_ORDER:
        raise ValueError(f"unknown stage {stage!r}; expected one of {io.STAGE_ORDER}")

    versions = io.plan_versions(cfg)
    ref = io.artifact_ref(cfg, stage, versions)
    log = get_logger(f"scrna_pipeline.stages.{stage}").bind(
        dataset=cfg.dataset.name, stage=stage, version=ref.version
    )

    if ref.is_complete and not force:
        log.info("artifact already exists; skipping", extra={"path": str(ref.path)})
        io.update_latest(ref)
        return StageResult(ref=ref, status="skipped", duration_s=0.0)

    # Every earlier stage's artifact is available to this stage, and must be complete.
    inputs: dict[str, io.ArtifactRef] = {}
    for prior in io.STAGE_ORDER[: io.STAGE_ORDER.index(stage)]:
        prior_ref = io.artifact_ref(cfg, prior, versions)
        if not prior_ref.is_complete:
            raise MissingUpstreamError(
                f"stage {stage!r} needs {prior!r} v={prior_ref.version} at {prior_ref.path}, "
                "which is missing or incomplete; run the upstream stage first"
            )
        inputs[prior] = prior_ref

    started_at, t0 = utcnow(), time.perf_counter()
    log.info("stage started")
    with io.staging_dir(ref.path, overwrite=force) as tmp:
        ctx = StageContext(
            cfg=cfg, stage=stage, version=ref.version, output_dir=tmp, inputs=inputs, log=log
        )
        _registry()[stage](ctx)
        duration = round(time.perf_counter() - t0, 3)

        outputs = [
            {"file": p.name, "bytes": p.stat().st_size, "sha256": io.sha256_file(p)}
            for p in sorted(tmp.iterdir())
            if p.is_file()
        ]
        manifest = {
            "dataset": cfg.dataset.name,
            "stage": stage,
            "layer": io.LAYER_FOR_STAGE[stage],
            "version": ref.version,
            "version_inputs": io.stage_version_inputs(
                cfg, stage, versions[io.upstream_stage(stage)] if io.upstream_stage(stage) else None
            ),
            "upstream": {s: r.version for s, r in inputs.items()},
            "started_at": started_at,
            "finished_at": utcnow(),
            "duration_s": duration,
            "metrics": ctx.metrics,
            "outputs": outputs,
            "environment": environment_info(),
        }
        io.write_json(manifest, tmp / io.MANIFEST_NAME)
        io.mark_success(tmp)

    io.update_latest(ref)
    log.info("stage finished", extra={"duration_s": duration, "metrics": ctx.metrics})
    return StageResult(ref=ref, status="executed", duration_s=duration)


def run_pipeline(
    cfg: PipelineConfig, stages: list[str] | None = None, force: bool = False
) -> list[StageResult]:
    """Run stages in dependency order. ``stages`` defaults to all of them."""
    selected = list(io.STAGE_ORDER) if not stages else stages
    unknown = [s for s in selected if s not in io.STAGE_ORDER]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}; expected a subset of {io.STAGE_ORDER}")
    ordered = [s for s in io.STAGE_ORDER if s in selected]
    return [run_stage(cfg, s, force=force) for s in ordered]
