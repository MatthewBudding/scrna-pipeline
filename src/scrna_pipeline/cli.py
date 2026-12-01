"""Command-line entry point.

Examples::

    # whole pipeline (stages already done are skipped)
    scrna-pipeline run --dataset config/datasets/pbmc3k.yaml

    # one stage, e.g. from an Airflow task
    scrna-pipeline run --dataset config/datasets/pbmc3k.yaml --stages qc

    # show what each stage's artifact version would be, and whether it exists
    scrna-pipeline plan --dataset config/datasets/pbmc3k.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid

from scrna_pipeline import io
from scrna_pipeline.config import load_config
from scrna_pipeline.utils.logging import configure_logging, get_logger
from scrna_pipeline.utils.metadata import utcnow


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scrna-pipeline", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default="config/pipeline.yaml", help="pipeline config YAML")
        p.add_argument("--dataset", required=True, help="dataset config YAML")
        p.add_argument("--log-level", default="INFO")

    run = sub.add_parser("run", help="run pipeline stages")
    common(run)
    run.add_argument(
        "--stages",
        default=None,
        help=f"comma-separated subset of {','.join(io.STAGE_ORDER)} (default: all)",
    )
    run.add_argument("--force", action="store_true", help="recompute even if artifacts exist")

    plan = sub.add_parser("plan", help="show stage versions and artifact status")
    common(plan)
    return parser


def _cmd_plan(cfg) -> int:
    versions = io.plan_versions(cfg)
    for stage in io.STAGE_ORDER:
        ref = io.artifact_ref(cfg, stage, versions)
        status = "done" if ref.is_complete else "pending"
        print(f"{stage:<10} v={ref.version}  {status:<8} {ref.path}")
    return 0


def _cmd_run(cfg, stages: list[str] | None, force: bool) -> int:
    from scrna_pipeline.runner import run_pipeline

    run_id = f"{utcnow().replace(':', '').replace('-', '')[:15]}-{uuid.uuid4().hex[:6]}"
    log = get_logger("scrna_pipeline.cli").bind(run_id=run_id, dataset=cfg.dataset.name)
    record = {
        "run_id": run_id,
        "dataset": cfg.dataset.name,
        "started_at": utcnow(),
        "stages_requested": stages or list(io.STAGE_ORDER),
        "force": force,
    }
    runs_dir = cfg.paths.data_root / "runs" / cfg.dataset.name
    runs_dir.mkdir(parents=True, exist_ok=True)

    try:
        results = run_pipeline(cfg, stages, force=force)
        record["status"] = "success"
        record["stages"] = [
            {
                "stage": r.ref.stage,
                "version": r.ref.version,
                "status": r.status,
                "duration_s": r.duration_s,
                "path": str(r.ref.path),
            }
            for r in results
        ]
        return_code = 0
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        log.exception("pipeline run failed")
        return_code = 1
    finally:
        record["finished_at"] = utcnow()
        io.write_json(record, runs_dir / f"{run_id}.json")

    log.info("pipeline run finished", extra={"status": record["status"]})
    if return_code == 0:
        print(json.dumps(record["stages"], indent=2))
    return return_code


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging(args.log_level)
    cfg = load_config(args.config, args.dataset)

    if args.command == "plan":
        return _cmd_plan(cfg)
    stages = [s.strip() for s in args.stages.split(",")] if args.stages else None
    return _cmd_run(cfg, stages, args.force)


if __name__ == "__main__":
    sys.exit(main())
