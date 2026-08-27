#!/usr/bin/env python3
"""Regenerate the RF result figures in `docs/img/` from logged artifacts.

Nothing here is hand-drawn or hand-entered: every number is read from the
training history stored inside the checkpoint by `scripts/train_rf.py` and
from the eval JSON written by `scripts/eval_rf.py`. Re-run this after any
new training run and the figures follow the data.

Usage:
    python scripts/plot_rf_results.py
    python scripts/plot_rf_results.py --checkpoint weights/rf_cnn_run3.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: this runs on a box with no display
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# --- Palette -------------------------------------------------------------
# Validated categorical slots 1-3 (blue / orange / aqua) and the blue
# sequential ramp. Colour is assigned per-entity (run 1/2/3 keep their hue in
# every figure), never per-rank.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # run 1, run 2, run 3
SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
            "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
BLUES = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)


def style_axes(ax) -> None:
    """Recessive grid and axes; ink for text, never a series colour."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=INK_2, labelsize=9, length=3, width=1.0)
    ax.grid(True, color=AXIS, linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)


def training_curve(history: list[dict], best_epoch: int, out: Path) -> None:
    """Loss and val macro F1 on separate panels sharing the epoch axis.

    Deliberately NOT a dual-axis chart: loss (~0.84-1.23) and macro F1 (0-1)
    are different scales, and overlaying them on twin y-axes invites reading a
    crossing point that means nothing.
    """
    epochs = [h["epoch"] for h in history]
    loss = [h["train_loss"] for h in history]
    f1 = [h.get("val_macro_f1") for h in history]

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8, 5.6), sharex=True, gridspec_kw={"hspace": 0.18}
    )
    fig.patch.set_facecolor(SURFACE)

    top.plot(epochs, loss, color=SERIES[0], linewidth=2.0,
             marker="o", markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=1.2)
    top.set_ylabel("training loss", color=INK_2, fontsize=10)
    top.set_title("RF training — run 3 (n_fft 1024, 48 windows/segment)",
                  color=INK, fontsize=12, pad=10, loc="left")
    style_axes(top)

    bottom.plot(epochs, f1, color=SERIES[1], linewidth=2.0,
                marker="o", markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=1.2)
    bottom.set_ylabel("val macro F1", color=INK_2, fontsize=10)
    bottom.set_xlabel("epoch", color=INK_2, fontsize=10)
    bottom.set_ylim(0, 1)
    style_axes(bottom)

    # Mark the selected epoch -- the checkpoint is this point, not the last one.
    best = next(h for h in history if h["epoch"] == best_epoch)
    bottom.axvline(best_epoch, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=0)
    # Park the callout in the empty band under the curve so it never sits on
    # the line, and point at the selected epoch instead.
    bottom.annotate(
        f"selected: epoch {best_epoch}  ·  val macro F1 {best['val_macro_f1']:.3f}",
        xy=(best_epoch, best["val_macro_f1"]), xycoords="data",
        xytext=(0.30, 0.12), textcoords="axes fraction",
        ha="left", va="center", fontsize=9, color=INK_2,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=SURFACE, edgecolor=AXIS, linewidth=0.8),
        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=1.0,
                        shrinkA=2, shrinkB=4, connectionstyle="arc3,rad=0.12"),
    )
    top.set_xticks(epochs)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def confusion_heatmap(report: dict, out: Path) -> None:
    """Row-normalised heatmap with raw counts printed in each cell.

    Colour encodes the share of each true class (a sequential single hue,
    light->dark), because raw counts would just render the class imbalance.
    The counts stay visible as text so nothing is hidden by the normalisation.
    """
    classes = report["classes"]
    matrix = report["confusion_matrix"]
    totals = [max(sum(row), 1) for row in matrix]
    shares = [[v / t for v in row] for row, t in zip(matrix, totals)]

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    fig.patch.set_facecolor(SURFACE)
    im = ax.imshow(shares, cmap=BLUES, vmin=0, vmax=1)

    ax.set_xticks(range(len(classes)), classes, fontsize=10, color=INK_2)
    ax.set_yticks(range(len(classes)), classes, fontsize=10, color=INK_2)
    ax.set_xlabel("predicted", color=INK_2, fontsize=10)
    ax.set_ylabel("true", color=INK_2, fontsize=10)
    ax.set_title(
        f"RF test confusion — run 3, {report['n_samples']:,} windows\n"
        f"cell = count, colour = share of that true class",
        color=INK, fontsize=11.5, pad=12, loc="left",
    )
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            # Ink flips to the light surface colour on dark cells for contrast.
            ax.text(j, i, f"{count}\n{shares[i][j]:.0%}", ha="center", va="center",
                    fontsize=9.5, color=SURFACE if shares[i][j] > 0.55 else INK)
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("share of true class", color=INK_2, fontsize=9)
    cbar.ax.tick_params(colors=INK_2, labelsize=8, length=2)
    cbar.outline.set_visible(False)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def run_comparison(reports: dict[int, dict], out: Path) -> None:
    """Grouped bars across the three runs.

    Every bar carries its value as a direct label: one palette slot sits below
    3:1 against the surface, and the documented relief for that is visible
    labels rather than relying on the fill alone.
    """
    metrics = [("accuracy", "accuracy"),
               ("balanced_accuracy", "balanced\naccuracy"),
               ("macro_f1", "macro F1")]
    runs = sorted(reports)
    width = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.patch.set_facecolor(SURFACE)

    for slot, run in enumerate(runs):
        r = reports[run]
        values = [r["accuracy"], r["balanced_accuracy"], r["macro"]["f1"]]
        # 2px surface gap between adjacent bars
        positions = [i + (slot - 1) * (width + 0.02) for i in range(len(metrics))]
        bars = ax.bar(positions, values, width, label=f"run {run}",
                      color=SERIES[slot], edgecolor=SURFACE, linewidth=1.6)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.3f}",
                    ha="center", va="bottom", fontsize=8.5, color=INK_2)

    ax.set_xticks(range(len(metrics)), [label for _, label in metrics],
                  fontsize=10, color=INK_2)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("score (test split)", color=INK_2, fontsize=10)
    ax.set_title("RF 4-class test results across runs", color=INK, fontsize=12,
                 pad=10, loc="left")
    legend = ax.legend(frameon=False, fontsize=9.5, ncol=3,
                       loc="upper left", bbox_to_anchor=(0, 1.0))
    for text in legend.get_texts():
        text.set_color(INK_2)
    style_axes(ax)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="weights/rf_cnn_run3.pt",
                        help="checkpoint whose logged history is plotted")
    parser.add_argument("--eval-json", default="docs/rf_eval_drone_type_test_run3.json")
    parser.add_argument("--compare", nargs="*",
                        default=["docs/rf_eval_drone_type_test_run1.json",
                                 "docs/rf_eval_drone_type_test_run2.json",
                                 "docs/rf_eval_drone_type_test_run3.json"])
    parser.add_argument("--out-dir", default="docs/img")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    history = ckpt.get("history") or []
    if not history:
        print(f"ERROR: {args.checkpoint} has no logged history", file=sys.stderr)
        return 1
    training_curve(history, ckpt.get("best_epoch", history[-1]["epoch"]),
                   out_dir / "rf_training_curve.png")

    with open(args.eval_json) as f:
        report = json.load(f)
    confusion_heatmap(report, out_dir / "rf_confusion_matrix.png")

    reports = {}
    for path in args.compare:
        p = Path(path)
        if not p.exists():
            print(f"WARNING: {p} missing, skipping", file=sys.stderr)
            continue
        with open(p) as f:
            reports[int(p.stem[-1])] = json.load(f)
    if len(reports) < 2:
        print("ERROR: need at least two eval JSONs to compare", file=sys.stderr)
        return 1
    run_comparison(reports, out_dir / "rf_run_comparison.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
