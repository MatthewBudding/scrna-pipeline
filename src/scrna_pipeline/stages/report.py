"""Report: run summary table + human-readable QC/annotation report.

Outputs (in the curated artifact, and copied to ``<reports_root>/<dataset>/v=<version>/``)
-------
report.md              QC + clustering + annotation summary with provenance
qc_distributions.png   per-cell QC metric histograms with filter thresholds
umap_cell_types.png    UMAP coloured by assigned cell type
run_summary.parquet    one row of headline metrics for this run (for cross-run tracking)
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from scrna_pipeline import io  # noqa: E402
from scrna_pipeline.stages.annotate import UNKNOWN  # noqa: E402
from scrna_pipeline.utils.metadata import environment_info  # noqa: E402

# Validated categorical palette (fixed order; colour follows the entity, never its rank).
CATEGORICAL = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
NEUTRAL = "#b4b4b4"  # "Unknown" and any categories beyond the eighth ("Other")
TEXT = "#1f1f1f"
TEXT_MUTED = "#6e6e6e"
GRID = "#e6e6e6"


def _style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT_MUTED)
    ax.yaxis.label.set_color(TEXT_MUTED)


def plot_qc_distributions(qc: pd.DataFrame, params, path: Path) -> None:
    panels = [
        ("n_genes_by_counts", "Genes detected per cell", [params.min_genes, params.max_genes]),
        ("total_counts", "UMI counts per cell", [params.min_counts, params.max_counts]),
        ("pct_counts_mt", "% mitochondrial counts", [params.max_pct_mt]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), dpi=150)
    for ax, (col, title, thresholds) in zip(axes, panels, strict=True):
        ax.hist(qc[col], bins=60, color=CATEGORICAL[0], edgecolor="white", linewidth=0.5)
        for t in (t for t in thresholds if t is not None):
            ax.axvline(t, color=TEXT, linestyle="--", linewidth=1)
            ax.annotate(
                f"{t:g}",
                xy=(t, 1),
                xycoords=("data", "axes fraction"),
                xytext=(3, -12),
                textcoords="offset points",
                color=TEXT,
                fontsize=8,
            )
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel("cells")
        _style(ax)
    fig.suptitle(
        "Per-cell QC metrics before filtering (dashed: thresholds)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_umap(cells: pd.DataFrame, type_order: list[str], path: Path) -> None:
    present = [t for t in type_order if t in set(cells["cell_type"])]
    present += sorted(set(cells["cell_type"]) - set(present) - {UNKNOWN})
    colors = {
        t: (CATEGORICAL[i] if i < len(CATEGORICAL) else NEUTRAL) for i, t in enumerate(present)
    }
    colors[UNKNOWN] = NEUTRAL

    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    anchors: dict[str, tuple[float, float]] = {}
    for cell_type in present + ([UNKNOWN] if UNKNOWN in set(cells["cell_type"]) else []):
        sub = cells[cells["cell_type"] == cell_type]
        ax.scatter(
            sub["umap_1"],
            sub["umap_2"],
            s=4,
            color=colors[cell_type],
            linewidths=0,
            label=f"{cell_type} ({len(sub)})",
            rasterized=True,
        )
        anchors[cell_type] = (sub["umap_1"].median(), sub["umap_2"].median())

    # Direct labels at each category's median position (text stays in text ink),
    # nudged apart vertically where intermixed populations put them on top of each other.
    ax.autoscale_view()
    to_axes = ax.transData + ax.transAxes.inverted()
    placed: list[tuple[float, float, float]] = []  # (x, y, half-width) in axes fraction
    for cell_type, xy in sorted(anchors.items(), key=lambda kv: -kv[1][1]):
        x, y = to_axes.transform(xy)
        half_w, line_h = 0.0075 * len(cell_type), 0.045
        for _ in range(20):
            clash = [p for p in placed if abs(p[0] - x) < p[2] + half_w and abs(p[1] - y) < line_h]
            if not clash:
                break
            y = min(p[1] for p in clash) - line_h
        placed.append((x, y, half_w))
        ax.annotate(
            cell_type,
            (x, y),
            xycoords="axes fraction",
            ha="center",
            va="center",
            fontsize=8,
            color=TEXT,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.75},
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("Cells by assigned cell type", fontsize=11, loc="left")
    _style(ax)
    ax.grid(False)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        fontsize=8,
        markerscale=3,
        labelcolor=TEXT,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    def fmt(v):
        return floatfmt.format(v) if isinstance(v, float) else str(v)

    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def run(ctx) -> None:
    cfg, out = ctx.cfg, ctx.output_dir
    manifests = {stage: ref.manifest() for stage, ref in ctx.inputs.items()}
    m = {stage: man["metrics"] for stage, man in manifests.items()}

    qc = io.read_parquet(ctx.input_path("qc", "qc_metrics.parquet"))
    clusters = io.read_parquet(ctx.input_path("annotate", "cluster_annotations.parquet"))
    cells = io.read_parquet(ctx.input_path("annotate", "cells.parquet"))

    plot_qc_distributions(qc, cfg.params.qc, out / "qc_distributions.png")
    has_umap = "umap_1" in cells.columns
    if has_umap:
        plot_umap(cells, list(cfg.params.annotate.markers), out / "umap_cell_types.png")

    summary = pd.DataFrame(
        [
            {
                "dataset": cfg.dataset.name,
                "report_version": ctx.version,
                **{f"{s}_version": man["version"] for s, man in manifests.items()},
                "source_sha256": m["ingest"]["source_sha256"],
                "n_cells_raw": m["ingest"]["n_cells"],
                "n_genes_raw": m["ingest"]["n_genes"],
                "n_cells_qc": m["qc"]["n_cells_out"],
                "frac_cells_retained": m["qc"]["frac_cells_retained"],
                "median_genes_per_cell": m["qc"]["median_genes_per_cell"],
                "median_pct_mt": m["qc"]["median_pct_mt"],
                "n_hvg": m["normalize"]["n_hvg"],
                "n_clusters": m["cluster"]["n_clusters"],
                "n_cell_types_assigned": m["annotate"]["n_cell_types_assigned"],
                "n_unknown_cells": m["annotate"]["n_unknown_cells"],
            }
        ]
    )
    io.write_parquet(summary, out / "run_summary.parquet")

    type_counts = (
        cells["cell_type"].value_counts().rename_axis("cell_type").reset_index(name="n_cells")
    )
    type_counts["fraction"] = (type_counts["n_cells"] / type_counts["n_cells"].sum()).round(3)
    failing = pd.DataFrame(
        sorted(m["qc"]["cells_failing_rule"].items()), columns=["rule", "cells_failing"]
    )
    cluster_view = clusters[
        ["cluster", "n_cells", "cell_type", "best_score", "runner_up", "margin", "ambiguous"]
    ]

    def _commit(man: dict) -> str:
        e = man["environment"]
        short = (e.get("git_commit") or "n/a")[:7]
        return short + (" (uncommitted changes)" if e.get("git_dirty") else "")

    # Each stage may have been produced by different code (cached stages are reused),
    # so record the commit per stage rather than assuming one for the whole run.
    versions = pd.DataFrame(
        [
            (s, man["version"], _commit(man), man["finished_at"], man["duration_s"])
            for s, man in manifests.items()
        ],
        columns=["stage", "version", "commit", "finished_at", "duration_s"],
    )
    env = environment_info()  # the code generating this report, not a cached stage

    warnings = [
        f"- **{cell_type}** has no cluster, but {n:,} cells individually match it best. "
        "It may have been merged into a neighbouring cluster."
        for cell_type, n in m["annotate"].get("unclaimed_cell_types", {}).items()
    ]
    if env.get("git_dirty"):
        warnings.append(
            "- The pipeline code had **uncommitted changes** when this ran, so the commit "
            "below does not fully describe the code that produced it."
        )

    lines = [
        f"# scRNA-seq pipeline report: `{cfg.dataset.name}`",
        "",
        cfg.dataset.description.strip(),
        "",
        "## Summary",
        "",
        f"- **Cells:** {m['ingest']['n_cells']:,} raw, {m['qc']['n_cells_out']:,} after QC "
        f"({m['qc']['frac_cells_retained']:.1%} retained)",
        f"- **Genes:** {m['ingest']['n_genes']:,} raw, {m['qc']['n_genes_out']:,} after QC, "
        f"{m['normalize']['n_hvg']:,} highly variable",
        f"- **Clusters:** {m['cluster']['n_clusters']} (Leiden, resolution "
        f"{cfg.params.cluster.resolution})",
        f"- **Cell types assigned:** {m['annotate']['n_cell_types_assigned']} "
        f"({m['annotate']['n_unknown_cells']} cells unknown)",
        "",
        "## Quality control",
        "",
        "![QC distributions](qc_distributions.png)",
        "",
        _md_table(failing),
        "",
        "A cell can fail more than one rule.",
        "",
        f"({m['annotate']['n_unknown_cells']} cells unknown)",
        "",
        *(["## Warnings", "", *warnings, ""] if warnings else []),
        "## Annotation",
        "",
        *(["![UMAP by cell type](umap_cell_types.png)", ""] if has_umap else []),
        _md_table(type_counts),
        "",
        "### Clusters",
        "",
        "`margin` is the gap between the best and second-best marker score. Low values flag "
        "clusters whose label is ambiguous.",
        "",
        _md_table(cluster_view),
        "",
        "## Provenance",
        "",
        f"- **Source:** `{m['ingest']['source_uri']}`",
        f"- **Source SHA-256:** `{m['ingest']['source_sha256']}`",
        f"- **Pipeline:** v{env['pipeline_version']}, commit `{env['git_commit'] or 'n/a'}`"
        + (" (with uncommitted changes)" if env.get("git_dirty") else ""),
        f"- **Python:** {env['python']}; "
        + ", ".join(f"{k} {v}" for k, v in env["packages"].items() if v),
        "",
        _md_table(versions),
        "",
    ]
    (out / "report.md").write_text("\n".join(lines))

    # Publish a copy outside the data lake for humans; same atomic-write guarantee.
    published = Path(cfg.paths.reports_root) / cfg.dataset.name / f"v={ctx.version}"
    with io.staging_dir(published, overwrite=True) as tmp:
        for f in out.iterdir():
            if f.is_file():
                shutil.copy2(f, tmp / f.name)

    ctx.metrics.update({"report_path": str(published / "report.md")})
