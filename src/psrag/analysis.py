"""Trend analysis over LLM-extracted fields (and CSB's own metadata) -> PNG charts.

Charts follow a small, consistent style: one hue for magnitude, fixed
categorical order (blue, orange) when two series are compared, recessive grid,
titles that say what is shown (not a conclusion), and the caveat on the chart.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
CAVEAT = (
    "Source: categories assigned by a local 3B LLM from 112 CSB reports (exploratory). First root-cause category matched a "
    "manual check in 11/17 reports; 'other' (41% of reports) not shown."
)


def _style(ax, grid_axis: str = "x") -> None:
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _pretty(s: str) -> str:
    out = s.replace("_", " ").capitalize()
    return out.replace("Process hazard analysis", "Process hazard analysis (PHA)").replace("Management of change", "Management of change (MOC)")


def causes_frame(extractions: dict[str, dict]) -> pd.DataFrame:
    """Long table: one row per (report, cause, equipment category)."""
    rows = []
    for rid, rec in extractions.items():
        eqs = rec.get("equipment_categories") or ["other"]
        for c in rec.get("causes", []):
            for eq in eqs:
                rows.append({"report_id": rid, "cause": c["category"], "root": c["is_root_cause"], "equipment": eq})
    return pd.DataFrame(rows)


def plot_top_causes(extractions: dict[str, dict], out: Path, top: int = 12) -> Path:
    """Horizontal bars: number of reports citing each cause category, split root vs contributing."""
    per_report: dict[str, Counter] = {"root": Counter(), "contrib": Counter()}
    for rec in extractions.values():
        roots = {c["category"] for c in rec.get("causes", []) if c["is_root_cause"]}
        contrib = {c["category"] for c in rec.get("causes", [])} - roots
        per_report["root"].update(roots)
        per_report["contrib"].update(contrib)
    total = per_report["root"] + per_report["contrib"]
    cats = [c for c, _ in total.most_common() if c != "other"][:top][::-1]
    r = np.array([per_report["root"][c] for c in cats])
    k = np.array([per_report["contrib"][c] for c in cats])
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(cats) + 1.6), dpi=160)
    y = np.arange(len(cats))
    ax.barh(y, r, height=0.62, color=BLUE, label="Root / primary cause", edgecolor="white", linewidth=1)
    ax.barh(y, k, left=r, height=0.62, color=ORANGE, label="Contributing cause", edgecolor="white", linewidth=1)
    for yi, tot in zip(y, r + k):
        ax.text(tot + 0.4, yi, str(int(tot)), va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(y, [_pretty(c) for c in cats], fontsize=9, color=TEXT)
    ax.set_xlabel(f"Number of reports (of {len(extractions)})", color=TEXT2, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Cause categories cited in CSB reports", loc="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.005, CAVEAT, fontsize=6.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_cause_by_equipment(extractions: dict[str, dict], out: Path, top_causes: int = 10, top_eq: int = 9) -> Path:
    """Heatmap: reports per (equipment category, cause category)."""
    df = causes_frame(extractions)
    df = df[(df.cause != "other") & (df.equipment != "other")].drop_duplicates(["report_id", "cause", "equipment"])
    causes = df.cause.value_counts().index[:top_causes]
    eqs = df.equipment.value_counts().index[:top_eq]
    mat = (
        df[df.cause.isin(causes) & df.equipment.isin(eqs)]
        .pivot_table(index="equipment", columns="cause", values="report_id", aggfunc="nunique", fill_value=0)
        .reindex(index=eqs, columns=causes, fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(eqs) + 2.8), dpi=160)
    im = ax.imshow(mat.values, cmap=SEQ, aspect="auto", vmin=0)
    vmax = mat.values.max() or 1
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8, color="white" if v > 0.55 * vmax else TEXT)
    ax.set_xticks(range(len(causes)), [_pretty(c) for c in causes], rotation=35, ha="right", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(eqs)), [_pretty(e) for e in eqs], fontsize=8, color=TEXT)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(causes)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(eqs)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Reports", color=TEXT2, fontsize=8)
    cb.outline.set_visible(False)
    ax.set_title("Cause categories by equipment involved (number of reports)", loc="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.005, CAVEAT + " A report can count in several cells.", fontsize=6.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_reports_by_decade_and_sector(meta: pd.DataFrame, out: Path) -> Path:
    """Metadata-only chart (no LLM): investigations per CSB sector label."""
    sector = meta["facility_type"].replace("", "Unlabelled").fillna("Unlabelled").value_counts()[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(sector) + 1.4), dpi=160)
    y = np.arange(len(sector))
    ax.barh(y, sector.values, height=0.62, color=BLUE)
    for yi, v in zip(y, sector.values):
        ax.text(v + 0.3, yi, str(v), va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(y, sector.index, fontsize=9, color=TEXT)
    ax.set_xlabel("Investigations in corpus", color=TEXT2, fontsize=9)
    _style(ax)
    ax.set_title("Corpus: CSB investigations by CSB sector label", loc="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.005, "Source: csb.gov 'Accident Type' field.", fontsize=6.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_retrieval_comparison(metrics: pd.DataFrame, out: Path, metric: str = "evidence_recall@5") -> Path:
    """Grouped bars: ``metric`` for each retriever, one bar per chunking strategy."""
    order = ["bm25", "dense", "hybrid", "hybrid_rerank"]
    labels = {"bm25": "BM25", "dense": "Dense (bge-small)", "hybrid": "Hybrid (RRF)", "hybrid_rerank": "Hybrid + re-rank"}
    piv = metrics.pivot(index="retrieval", columns="chunking", values=metric).reindex(order)
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
    y = np.arange(len(order))
    h = 0.36
    for i, (strat, color, name) in enumerate([("fixed", BLUE, "Fixed 220-word window"), ("structure", ORANGE, "Structure-aware")]):
        vals = piv[strat].values
        ax.barh(y + (i - 0.5) * (h + 0.04), vals, height=h, color=color, label=name)
        for yi, v in zip(y, vals):
            ax.text(v + 0.01, yi + (i - 0.5) * (h + 0.04), f"{v:.2f}", va="center", fontsize=7.5, color=TEXT2)
    ax.set_yticks(y, [labels[o] for o in order], fontsize=9, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"Evidence recall@5 (n = {int(metrics.n_questions.iloc[0])} questions)", color=TEXT2, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("Gold evidence passage retrieved in the top 5", loc="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.005, "Evidence recall = a top-5 chunk contains the reference quote written from the report.", fontsize=6.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return out
