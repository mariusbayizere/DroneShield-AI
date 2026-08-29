#!/usr/bin/env python3
"""Regenerate the Monte Carlo fusion figure from the logged results.

Nothing here is hand-drawn or hand-entered: every value is read from
`docs/fusion_monte_carlo.json`, written by `scripts/fusion_monte_carlo.py`.
Re-run the simulation and re-run this, and the figure follows the data. Same
pattern as `scripts/plot_rf_results.py` from Phase 1.

The figure carries its own provenance label, because a chart travels further
than the document it was embedded in and must not be mistaken for measured
fusion accuracy.

Usage:
    python scripts/plot_fusion_monte_carlo.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: this runs on a box with no display
import matplotlib.pyplot as plt  # noqa: E402

# --- Palette -------------------------------------------------------------
# Same validated categorical slots as the Phase 1 figures, so a reader moving
# between them is not relearning the colour language. Slot 1 (blue) is the
# best single sensor, slot 2 (orange) is fusion. Colour follows the entity.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
AXIS = "#c3c2b7"
SINGLE = "#2a78d6"
FUSED = "#eb6834"


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=INK_2, labelsize=9, length=3, width=1.0)
    ax.grid(True, color=AXIS, linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)


def figure(payload: dict, out: Path) -> None:
    runs = sorted(payload["runs"], key=lambda r: r["rho"])
    rho = [r["rho"] for r in runs]
    single = [r["best_single_f1"] for r in runs]
    fused = [r["fused"]["f1"] for r in runs]
    gain = [r["fusion_f1_gain_over_best_single"] for r in runs]
    best_name = runs[0]["best_single_modality"]
    config = payload["config"]

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8.0, 6.4), sharex=True,
        gridspec_kw={"hspace": 0.16, "height_ratios": [1.35, 1.0]},
    )
    fig.patch.set_facecolor(SURFACE)

    # --- top: F1 of both, against assumed correlation --------------------
    top.plot(rho, single, color=SINGLE, linewidth=2.0, marker="o", markersize=8,
             markeredgecolor=SURFACE, markeredgewidth=1.6,
             label=f"best single sensor ({best_name})", zorder=3)
    top.plot(rho, fused, color=FUSED, linewidth=2.0, marker="o", markersize=8,
             markeredgecolor=SURFACE, markeredgewidth=1.6,
             label="fused (Eq. 2, fixed weights)", zorder=4)
    top.set_ylabel("F1 at best operating point", color=INK_2, fontsize=10)
    top.set_title(
        "Monte Carlo fusion estimate: benefit depends entirely on an assumption",
        color=INK, fontsize=12.5, pad=10, loc="left")
    style_axes(top)
    top.legend(frameon=False, fontsize=9.5, labelcolor=INK_2, loc="lower left")

    # Direct labels (<=4 series), so identity is never colour-alone.
    top.annotate(f"{fused[-1]:.4f}", (rho[-1], fused[-1]), textcoords="offset points",
                 xytext=(8, -2), fontsize=9, color=INK_2, va="center")
    top.annotate(f"{single[-1]:.4f}", (rho[-1], single[-1]), textcoords="offset points",
                 xytext=(8, 2), fontsize=9, color=INK_2, va="center")

    # --- bottom: the gain, with a zero reference -------------------------
    bottom.axhline(0.0, color=INK_2, linewidth=1.2, zorder=2)
    # One colour: every bar is the same quantity (fusion's gain). Sign is
    # carried by position against the zero line, not by a second hue -- a
    # second hue here would collide with blue's "single sensor" identity above.
    bottom.bar(rho, gain, width=0.10, color=FUSED, zorder=3,
               edgecolor=SURFACE, linewidth=1.5)
    for x, g in zip(rho, gain):
        bottom.annotate(f"{g:+.4f}", (x, g), textcoords="offset points",
                        xytext=(0, 8 if g >= 0 else -16), ha="center",
                        fontsize=9.5, color=INK_2)
    bottom.set_ylabel("fused F1 − best single F1", color=INK_2, fontsize=10)
    bottom.set_xlabel("ρ — ASSUMED correlation between sensor errors (not measured)",
                      color=INK_2, fontsize=10)
    style_axes(bottom)
    bottom.set_xticks(rho)
    span = max(abs(min(gain)), abs(max(gain)))
    bottom.set_ylim(-span * 1.85, span * 1.85)

    # Region labels pinned to the panel edge rather than arrows to points --
    # arrows collided with the value labels on the negative bars.
    bottom.text(0.012, 0.90, "fusion helps  ▲", transform=bottom.transAxes,
                fontsize=9, color=INK_2, va="top", ha="left")
    bottom.text(0.012, 0.10, "fusion hurts  ▼", transform=bottom.transAxes,
                fontsize=9, color=INK_2, va="bottom", ha="left")

    # The narrow band is itself the finding: state it rather than let the
    # zoomed axis imply the differences are large.
    top.text(0.995, 0.955,
             f"all values lie in {min(single + fused):.3f}–{max(single + fused):.3f}: "
             f"headroom is near zero",
             transform=top.transAxes, fontsize=8.6, color=MUTED,
             ha="right", va="top", style="italic")

    caption = (
        f"SIMULATION — real per-modality confidence distributions, but events are "
        f"synthetically paired, not real synchronized recordings.\n"
        f"{config['events']:,} events/point, prevalence {config['prevalence']}, "
        f"weights α{config['fusion_weights']['rf']} β{config['fusion_weights']['acoustic']} "
        f"γ{config['fusion_weights']['visual']}. Visual no-drone distribution is "
        f"ASSUMED ('{config['visual_negative_assumption']}') — DUT has 0 drone-free test images.\n"
        f"Which ρ is real is unmeasurable without synchronized field data. Do not quote one point as "
        f"'the' fusion result."
    )
    fig.text(0.008, -0.055, caption, fontsize=8.2, color=MUTED, ha="left", va="top")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"-> {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="docs/fusion_monte_carlo.json")
    parser.add_argument("--out", default="docs/img/fusion_monte_carlo.png")
    args = parser.parse_args()

    path = Path(args.results)
    if not path.exists():
        print(f"ERROR: {path} not found -- run scripts/fusion_monte_carlo.py first")
        return 1
    figure(json.loads(path.read_text()), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
