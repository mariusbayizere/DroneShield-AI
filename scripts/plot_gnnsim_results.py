#!/usr/bin/env python3
"""Regenerate the Phase 7 GNN-SIM figure from the logged evaluation JSON.

# SIMULATION DATA -- not field validated (project rule 2)

Nothing hand-drawn or hand-entered: every value, including the
excluding-noise decomposition, is computed from `docs/gnnsim_eval.json`.
Same pattern as the RF, fusion, Phase 5 and Phase 6 plots.

## The one thing this figure must not let a reader do

GNN-SIM's mean robustness advantage is 0.0769 points, but **almost all of it
comes from a single shift**: excluding observation noise it falls to 0.0267.
A plain grouped bar chart would let that average read as uniform robustness,
so the noise group is shaded and called out, and the decomposition is printed
on the chart rather than left to the caption.

Usage:
    python scripts/plot_gnnsim_results.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
AXIS = "#c3c2b7"
HIGHLIGHT = "#f2ece0"      # warm neutral band behind the driving condition
GNN = "#2a78d6"
BASELINE = "#eb6834"

LABELS = {
    "jitter": "coordination\njitter",
    "noise": "observation\nnoise",
    "geometry": "site\ngeometry",
    "all": "ALL\ncombined",
}
DRIVER = "noise"


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=INK_2, labelsize=9, length=3, width=1.0)
    ax.grid(True, axis="y", color=AXIS, linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)


def figure(report: dict, out: Path) -> None:
    in_dist = report["in_distribution"]
    ood = report["out_of_distribution"]
    keys = list(ood)

    names = ["in-distribution"] + [LABELS.get(k, k) for k in keys]
    gnn = [in_dist["gnn_accuracy"]] + [ood[k]["gnn_accuracy"] for k in keys]
    base = [in_dist["baseline_accuracy"]] + [ood[k]["baseline_accuracy"]
                                             for k in keys]
    # Recomputed here from the same JSON, never hard-coded.
    advantage_all = report["robustness_advantage_points"]
    others = [k for k in keys if k != DRIVER]
    advantage_without = (
        float(np.mean([ood[k]["baseline_drop_from_in_distribution"] for k in others]))
        - float(np.mean([ood[k]["gnn_drop_from_in_distribution"] for k in others]))
    )
    driver_position = keys.index(DRIVER) + 1 if DRIVER in keys else None

    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    fig.patch.set_facecolor(SURFACE)

    if driver_position is not None:
        ax.axvspan(driver_position - 0.5, driver_position + 0.5,
                   color=HIGHLIGHT, zorder=0)

    ax.bar(x - width / 2 - 0.01, gnn, width, color=GNN, label="GNN-SIM (GAT + LSTM)",
           edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.bar(x + width / 2 + 0.01, base, width, color=BASELINE,
           label="trivial baseline (11 summary statistics)", edgecolor=SURFACE,
           linewidth=1.5, zorder=3)

    for i, (g, b) in enumerate(zip(gnn, base)):
        ax.annotate(f"{g:.3f}", (i - width / 2 - 0.01, g), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=8.8,
                    color=INK_2)
        ax.annotate(f"{b:.3f}", (i + width / 2 + 0.01, b), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=8.8,
                    color=INK_2)
        lift = g - b
        # Losses are marked, not just signed: two of five conditions are losses
        # and a bare "-0.018" is easy to skim past.
        # Two lines, not one: the single-line form ran the first two groups'
        # labels into each other.
        text = (f"lift {lift:+.3f}" if lift >= 0
                else f"lift {lift:+.3f}\n▼ GNN worse")
        ax.annotate(text, (i, max(g, b)), xytext=(0, 22),
                    textcoords="offset points", ha="center", fontsize=9,
                    color=INK, linespacing=1.35,
                    weight="bold" if abs(lift) > 0.1 else "normal")

    chance = 0.25
    ax.axhline(chance, color=MUTED, linewidth=1.4, linestyle=(0, (3, 3)), zorder=1)
    ax.set_xlim(-0.9, len(names) - 0.35)
    ax.annotate(f"chance {chance:.2f}", (-0.87, chance), xytext=(0, 4),
                textcoords="offset points", fontsize=9, color=INK_2, ha="left")

    if driver_position is not None:
        ax.annotate(
            "this single shift drives\nalmost the whole average",
            (driver_position, 0.055), xycoords=("data", "axes fraction"),
            ha="center", va="bottom", fontsize=9, color=INK_2, style="italic")

    # The decomposition, stated on the chart rather than left to the caption.
    # Sits between the title and the legend, reading as a subtitle rather than
    # floating above the title.
    ax.text(
        0.0, 1.105,
        f"mean robustness advantage: {advantage_all:+.3f}   —   "
        f"EXCLUDING observation noise: {advantage_without:+.3f}",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=10.5, color=INK,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=HIGHLIGHT,
                  edgecolor=AXIS, linewidth=1.0))

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5, color=INK_2)
    ax.set_ylabel("accuracy", color=INK_2, fontsize=10)
    ax.set_ylim(0, 1.22)
    ax.set_title("GNN-SIM vs a trivial baseline: it loses in-distribution, and its "
                 "robustness edge is noise-specific",
                 color=INK, fontsize=12.5, pad=74, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK_2, ncol=2,
              loc="lower left", bbox_to_anchor=(0.0, 1.005))

    caption = (
        "SIMULATION DATA — not field validated. Generated by scripts/plot_gnnsim_results.py from docs/gnnsim_eval.json — not hand-drawn; the excluding-noise\n"
        "decomposition is recomputed from the same file. A 3.2M-parameter graph attention network is BEATEN by 11 summary statistics and a logistic regression\n"
        "in-distribution, and under coordination jitter — two of five conditions. The baseline's jitter drop is exactly 0.000: its features are insensitive to\n"
        "positional sloppiness, while a model reading geometry directly is not. Both models fall to 0.70–0.79 under geometry and combined shift against 0.25\n"
        "chance, so degrading less is not holding up. Coordination classes are AUTHORED ARCHETYPES — a second layer of invention on Phase 5's per-drone ones —\n"
        "and every shift is a shift of our OWN generator's parameters, so none of this is evidence about real swarms."
    )
    fig.text(0.008, -0.10, caption, fontsize=8.2, color=MUTED, ha="left", va="top")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"-> {out}")
    print(f"   advantage all shifts {advantage_all:+.4f}, "
          f"excluding {DRIVER} {advantage_without:+.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="docs/gnnsim_eval.json")
    parser.add_argument("--out", default="docs/img/phase7_gnnsim.png")
    args = parser.parse_args()
    path = Path(args.results)
    if not path.exists():
        print(f"ERROR: {path} not found -- run scripts/eval_gnnsim.py first")
        return 1
    figure(json.loads(path.read_text()), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
