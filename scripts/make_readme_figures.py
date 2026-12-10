#!/usr/bin/env python3
"""Generate publication-quality README figures strictly from evidence/*.csv.

Outputs three colour-blind-safe PNGs (< 1 MB each, opaque white canvas for
legibility on both GitHub light and dark themes) into figures/:
  1. figures/fig_protocol_ladder.png  -- Hero 2-panel protocol ladder (UNSW & CIC18)
  2. figures/fig_replication_gate.png -- Published vs. reproduced P0 gate check
  3. figures/fig_paired_deltas.png    -- Seed-paired Delta Macro-F1 forest plot
"""
from __future__ import annotations

import pathlib
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
EVIDENCE_DIR = ROOT / "evidence"
FIG_DIR = ROOT / "figures"

# Okabe-Ito colour-blind-safe palette (high contrast on white canvas)
PALETTE = {
    "GraphIDS": "#0072B2",  # Blue
    "NEGSC": "#D55E00",     # Vermillion
    "XGBoost": "#009E73",   # Bluish green
    "tree1": "#CC79A7",     # Reddish purple
    "published": "#56B4E9", # Sky blue
    "repro": "#0072B2",     # Blue
    "neutral": "#4D4D4D",   # Dark grey
    "warn": "#E69F00",      # Orange
    "neg": "#D55E00",       # Vermillion
    "pos": "#009E73",       # Green
}


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.edgecolor": "#FFFFFF",
        "text.color": "#1F2937",
        "axes.labelcolor": "#1F2937",
        "axes.edgecolor": "#9CA3AF",
        "xtick.color": "#1F2937",
        "ytick.color": "#1F2937",
        "grid.color": "#E5E7EB",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#D1D5DB",
    })


def lookup(agg: pd.DataFrame, target: str, dataset: str, cell: str, metric: str) -> tuple[float, float]:
    row = agg[
        (agg["target"] == target)
        & (agg["dataset"] == dataset)
        & (agg["cell"] == cell)
        & (agg["metric"] == metric)
    ]
    if len(row) != 1:
        raise ValueError(f"Expected 1 row for {(target, dataset, cell, metric)}, got {len(row)}")
    r = row.iloc[0]
    return float(r["mean"]), float(r["ci95_half"])


def make_protocol_ladder(agg: pd.DataFrame) -> pathlib.Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=True, dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    # Left panel: NF-UNSW-NB15-v3
    unsw_rungs = [
        ("P0", "P0w1", "P0_random"),
        ("P1\n(dedup)", "P1dedup", "P1_dedup_rand"),
        ("P3b\n(w-day)", "P3b_wday", "P3b_withinday"),
        ("P1+P3b", "P3b_dedup_wday", "P13b_dedup_wday"),
        ("P3a\n(temp.)", "P3a_temporal", "P3a_temporal"),
        ("P5\n(label-free)", "P5only_labelfree", None),
        ("P1+P3b\n+P5", "P5_clean", None),
        ("P6\n(cross)", "P6_cic182unsw", "P6_cic182unsw"),
    ]
    ax = axes[0]
    xs = np.arange(len(unsw_rungs))

    for series_name, target, col_idx, marker, ls, offset in [
        ("GraphIDS (macro-F1)", "GraphIDS", 1, "o", "-", -0.10),
        ("Depth-1 Tree (macro-F1)", "tree1", 2, "s", "--", 0.0),
        ("XGBoost (macro-F1)", "XGBoost", 2, "^", ":", 0.10),
    ]:
        px, py, pe = [], [], []
        for i, rung in enumerate(unsw_rungs):
            cell = rung[col_idx]
            if cell is None:
                continue
            m, ci = lookup(agg, target, "UNSW", cell, "macro_f1")
            px.append(i + offset)
            py.append(m)
            pe.append(ci)
        ax.errorbar(
            px, py, yerr=pe, label=series_name,
            color=PALETTE[target], marker=marker, linestyle=ls,
            linewidth=2.0, markersize=6.5, capsize=3.5, elinewidth=1.4,
        )

    ax.set_title("NF-UNSW-NB15-v3 (5-seed mean ± 95% CI)")
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in unsw_rungs], fontsize=8.8)
    ax.set_ylabel("Macro-F1 (binary)")
    ax.set_ylim(-0.02, 1.09)
    ax.grid(True, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.annotate(
        "Benign threshold drift\n(TPR@1%FPR = 1.000)",
        xy=(6 - 0.10, 0.6018), xytext=(2.8, 0.25),
        fontsize=8.2, color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec="#D55E00", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.1),
    )
    ax.legend(loc="lower left", fontsize=8.4)

    # Right panel: NF-CSE-CIC-IDS2018-v3
    cic_rungs = [
        ("P0", "P0w2", "P0", "P0_random"),
        ("P1\n(dedup)", "P1dedup", "P1dedup", "P1_dedup_rand"),
        ("P3b\n(w-day)", "P3b_wday", "P3b_wday", "P3b_withinday"),
        ("P1+P3b", "P3b_dedup_wday", "P13b_dedup_wday", "P13b_dedup_wday"),
        ("P3a\n(temp.)", "P3a_temporal", None, "P3a_temporal"),
        ("P5\n(label-free)", "P5only_labelfree", None, None),
        ("P1+P3b\n+P5", "P5_clean", None, None),
        ("P6\n(cross)", "P6_unsw2cic18", None, "P6_unsw2cic18"),
    ]
    ax = axes[1]
    xs = np.arange(len(cic_rungs))

    for series_name, target, col_idx, metric, marker, ls, offset in [
        ("GraphIDS (macro-F1)", "GraphIDS", 1, "macro_f1", "o", "-", -0.12),
        ("NEGSC (binary macro-F1)", "NEGSC", 2, "binary_macro_f1", "D", "-", -0.04),
        ("Depth-1 Tree (macro-F1)", "tree1", 3, "macro_f1", "s", "--", 0.04),
        ("XGBoost (macro-F1)", "XGBoost", 3, "macro_f1", "^", ":", 0.12),
    ]:
        px, py, pe = [], [], []
        for i, rung in enumerate(cic_rungs):
            cell = rung[col_idx]
            if cell is None:
                continue
            m, ci = lookup(agg, target, "CIC18", cell, metric)
            px.append(i + offset)
            py.append(m)
            pe.append(ci)
        ax.errorbar(
            px, py, yerr=pe, label=series_name,
            color=PALETTE[target], marker=marker, linestyle=ls,
            linewidth=2.0, markersize=6.2, capsize=3.5, elinewidth=1.4,
        )

    ax.set_title("NF-CSE-CIC-IDS2018-v3 (5-seed mean ± 95% CI)")
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in cic_rungs], fontsize=8.8)
    ax.grid(True, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.annotate(
        "Opposite within-day\ncomposition shift:\nGraphIDS 80/10/10 vs.\nNEGSC 70/30",
        xy=(3 - 0.12, 0.5045), xytext=(0.25, 0.30),
        fontsize=7.9, color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#0072B2", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.1),
    )
    ax.legend(loc="lower left", fontsize=8.2)

    fig.suptitle(
        "Protocol-Ladder Attribution Across NetFlow-v3 Benchmarks (67/67 Complete Cells)",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig_protocol_ladder.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_replication_gate(agg: pd.DataFrame) -> pathlib.Path:
    # Published reference values from GraphIDS (NeurIPS 2025) & NEGSC (Computer Networks 2024)
    rows = [
        ("GraphIDS\nUNSW Macro-F1", 0.9961, *lookup(agg, "GraphIDS", "UNSW", "P0w1", "macro_f1"), "Reproduced"),
        ("GraphIDS\nUNSW PR-AUC", 0.9998, *lookup(agg, "GraphIDS", "UNSW", "P0w1", "pr_auc"), "Reproduced"),
        ("GraphIDS\nCIC18 Macro-F1", 0.9447, *lookup(agg, "GraphIDS", "CIC18", "P0w2", "macro_f1"), "Not repro."),
        ("GraphIDS\nCIC18 PR-AUC", 0.8819, *lookup(agg, "GraphIDS", "CIC18", "P0w2", "pr_auc"), "Not repro."),
        ("NEGSC CIC18\nWtd Multi-F1 (v2->v3)", 0.9743, *lookup(agg, "NEGSC", "CIC18", "P0", "multi_weighted_f1"), "Partial (v3)"),
    ]
    labels = [r[0] for r in rows]
    pub = np.array([r[1] for r in rows])
    rep = np.array([r[2] for r in rows])
    cis = np.array([r[3] for r in rows])
    verdicts = [r[4] for r in rows]

    fig, ax = plt.subplots(figsize=(10.2, 4.4), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    x = np.arange(len(rows))
    w = 0.35

    ax.bar(x - w / 2, pub, width=w, label="Published value", color=PALETTE["published"], edgecolor="#1F2937", linewidth=0.7)
    ax.bar(
        x + w / 2, rep, width=w, yerr=cis, capsize=4,
        label="Our P0 (5-seed mean ± 95% CI)", color=PALETTE["repro"],
        edgecolor="#1F2937", linewidth=0.7, error_kw=dict(elinewidth=1.3, ecolor="#111827"),
    )

    for i in range(len(rows)):
        gap_pp = (rep[i] - pub[i]) * 100.0
        top = max(pub[i], rep[i] + cis[i]) + 0.02
        badge_col = "#009E73" if verdicts[i] == "Reproduced" else ("#D55E00" if "Not" in verdicts[i] else "#E69F00")
        ax.text(
            x[i], min(top, 1.07),
            f"{gap_pp:+.2f} pp\n({verdicts[i]})",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=badge_col,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0)
    ax.set_ylabel("Score")
    ax.set_ylim(0.55, 1.15)
    ax.set_title("Replication Gate: Published Headline Scores vs. Pinned-Commit P0 Reproduction")
    ax.grid(True, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=9.0)

    fig.tight_layout()
    out = FIG_DIR / "fig_replication_gate.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_paired_deltas(paired: pd.DataFrame) -> pathlib.Path:
    specs = [
        ("GraphIDS", "UNSW", "P1dedup", "macro_f1", "GraphIDS UNSW · P1 (dedup)"),
        ("GraphIDS", "UNSW", "P3b_wday", "macro_f1", "GraphIDS UNSW · P3b (within-day)"),
        ("GraphIDS", "UNSW", "P3b_dedup_wday", "macro_f1", "GraphIDS UNSW · P1+P3b"),
        ("GraphIDS", "UNSW", "P3a_temporal", "macro_f1", "GraphIDS UNSW · P3a (global temp.)"),
        ("GraphIDS", "UNSW", "P5only_labelfree", "macro_f1", "GraphIDS UNSW · P5 (label-free)"),
        ("GraphIDS", "UNSW", "P5_clean", "macro_f1", "GraphIDS UNSW · P1+P3b+P5"),
        ("GraphIDS", "UNSW", "P6_cic182unsw", "macro_f1", "GraphIDS UNSW · P6 (CIC18->UNSW)"),
        ("GraphIDS", "CIC18", "P1dedup", "macro_f1", "GraphIDS CIC18 · P1 (dedup)"),
        ("GraphIDS", "CIC18", "P3b_wday", "macro_f1", "GraphIDS CIC18 · P3b (within-day)"),
        ("GraphIDS", "CIC18", "P3b_dedup_wday", "macro_f1", "GraphIDS CIC18 · P1+P3b"),
        ("GraphIDS", "CIC18", "P3a_temporal", "macro_f1", "GraphIDS CIC18 · P3a (global temp.)"),
        ("GraphIDS", "CIC18", "P5only_labelfree", "macro_f1", "GraphIDS CIC18 · P5 (label-free)"),
        ("GraphIDS", "CIC18", "P5_clean", "macro_f1", "GraphIDS CIC18 · P1+P3b+P5"),
        ("GraphIDS", "CIC18", "P6_unsw2cic18", "macro_f1", "GraphIDS CIC18 · P6 (UNSW->CIC18)"),
        ("NEGSC", "CIC18", "P1dedup", "binary_macro_f1", "NEGSC CIC18 · P1 (dedup, +E10)"),
        ("NEGSC", "CIC18", "P3b_wday", "binary_macro_f1", "NEGSC CIC18 · P3b (within-day)"),
        ("NEGSC", "CIC18", "P13b_dedup_wday", "binary_macro_f1", "NEGSC CIC18 · P1+P3b (+E10)"),
    ]

    labels, diffs, ci_h, excl0 = [], [], [], []
    for target, ds, cell, metric, label in specs:
        r = paired[
            (paired["target"] == target)
            & (paired["dataset"] == ds)
            & (paired["cell"] == cell)
            & (paired["metric"] == metric)
        ]
        if len(r) != 1:
            raise ValueError(f"Missing paired diff row: {(target, ds, cell, metric)}")
        row = r.iloc[0]
        labels.append(label)
        diffs.append(float(row["mean_diff"]))
        ci_h.append(float(row["ci95_half"]))
        excl0.append(bool(row["ci_excludes_0"]))

    fig, ax = plt.subplots(figsize=(10.2, 6.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    y = np.arange(len(labels))[::-1]

    ax.axvline(0.0, color="#6B7280", linestyle="--", linewidth=1.2)
    ax.axhline(9.5, color="#D1D5DB", linestyle=":", linewidth=1.0)
    ax.axhline(2.5, color="#D1D5DB", linestyle=":", linewidth=1.0)

    for yi, d, h, ex in zip(y, diffs, ci_h, excl0):
        col = PALETTE["neg"] if (ex and d < 0) else (PALETTE["pos"] if (ex and d > 0) else PALETTE["neutral"])
        ax.errorbar(
            d, yi, xerr=h, fmt="o", color=col,
            markersize=6.0, capsize=3.5, elinewidth=1.6,
        )
        ax.text(
            d + h + 0.015,
            yi, f"{d:+.3f}",
            va="center", ha="left",
            fontsize=8.2, color=col, fontweight="bold" if ex else "normal",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlabel("Seed-paired Δ Macro-F1 vs. P0 (5 seeds, 95% t-CI)")
    ax.set_xlim(-1.04, 0.28)
    ax.set_title("Seed-Paired Macro-F1 Contrasts vs. Published Protocol (P0)")
    ax.grid(True, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend proxy
    ax.plot([], [], "o", color=PALETTE["neg"], label="95% CI excludes 0 (drop)")
    ax.plot([], [], "o", color=PALETTE["neutral"], label="95% CI includes 0")
    ax.legend(loc="lower left", fontsize=8.6)

    fig.tight_layout()
    out = FIG_DIR / "fig_paired_deltas.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    agg = pd.read_csv(EVIDENCE_DIR / "aggregates.csv")
    paired = pd.read_csv(EVIDENCE_DIR / "paired_diffs.csv")

    outs = [
        make_protocol_ladder(agg),
        make_replication_gate(agg),
        make_paired_deltas(paired),
    ]
    for p in outs:
        kb = p.stat().st_size / 1024.0
        print(f"Wrote {p.relative_to(ROOT)} ({kb:.1f} KiB)")
        if kb >= 1024.0:
            raise RuntimeError(f"Figure {p} exceeds 1 MB limit ({kb:.1f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
