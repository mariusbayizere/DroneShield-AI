#!/usr/bin/env python3
"""Regenerate the Phase 5 validation figures from the logged JSON artifacts.

# SIMULATION DATA -- not field validated

Nothing is hand-drawn or hand-entered. Sources:

* `docs/benign_validation_uncalibrated.json` and `docs/benign_validation.json`
  -> `docs/img/phase5_calibration.png`
* `docs/ood_robustness.json` -> `docs/img/phase5_ood.png`

Same pattern as `scripts/plot_rf_results.py` and
`scripts/plot_fusion_monte_carlo.py`.

Usage:
    python scripts/plot_phase5_validation.py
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
# Validated categorical slots 1 and 2. Colour follows the entity: slot 1 is
# always the "before"/absolute condition, slot 2 the "after"/improved one.
BEFORE = "#2a78d6"
AFTER = "#eb6834"

COMPARABLE_FEATURES = ["heading_change_deg_s", "climb_angle_deg", "speed_cv"]
LABELS = {
    "heading_change_deg_s": "heading change\n(deg/s)",
    "climb_angle_deg": "climb angle\n(deg)",
    "speed_cv": "speed CV\n(dimensionless)",
}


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


def calibration_figure(before: dict, after: dict, out: Path) -> None:
    b, a = before["divergences"], after["divergences"]
    names = COMPARABLE_FEATURES
    y = np.arange(len(names))

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 4.2),
                                      gridspec_kw={"wspace": 0.42})
    fig.patch.set_facecolor(SURFACE)

    # --- left: KL divergence, before vs after -------------------------
    height = 0.34
    kl_before = [b[n]["kl_symmetric"] for n in names]
    kl_after = [a[n]["kl_symmetric"] for n in names]
    left.barh(y + height / 2 + 0.02, kl_before, height, color=BEFORE,
              label="before calibration", edgecolor=SURFACE, linewidth=1.5)
    left.barh(y - height / 2 - 0.02, kl_after, height, color=AFTER,
              label="after calibration", edgecolor=SURFACE, linewidth=1.5)
    for i, (vb, va) in enumerate(zip(kl_before, kl_after)):
        left.annotate(f"{vb:.3f}", (vb, i + height / 2 + 0.02),
                      xytext=(5, 0), textcoords="offset points",
                      va="center", fontsize=9, color=INK_2)
        left.annotate(f"{va:.3f}", (va, i - height / 2 - 0.02),
                      xytext=(5, 0), textcoords="offset points",
                      va="center", fontsize=9, color=INK_2)
    left.set_yticks(y)
    left.set_yticklabels([LABELS[n] for n in names], fontsize=9.5, color=INK_2)
    left.set_xlabel("symmetric KL vs real ADS-B  (lower is better)",
                    color=INK_2, fontsize=10)
    left.set_title("Divergence from 600 real civilian flights",
                   color=INK, fontsize=12, pad=10, loc="left")
    left.set_xlim(0, max(kl_before + kl_after) * 1.22)
    style_axes(left)
    left.legend(frameon=False, fontsize=9.5, labelcolor=INK_2, loc="lower right")

    # --- right: value relative to the real measurement ----------------
    # Normalized so "real" sits at 1.0, because the three features have
    # different units and could not otherwise share an axis.
    right.axvline(1.0, color=MUTED, linewidth=1.4, zorder=1)
    for i, name in enumerate(names):
        real = a[name]["real_mean"]
        rb, ra = b[name]["sim_mean"] / real, a[name]["sim_mean"] / real
        right.plot([rb, ra], [i, i], color=AXIS, linewidth=1.6, zorder=2)
        # "before" is drawn larger so it stays visible as a ring when a feature
        # did not move at all and the two markers coincide (speed CV).
        right.plot(rb, i, "o", markersize=13, color=BEFORE,
                   markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=3)
        right.plot(ra, i, "o", markersize=9, color=AFTER,
                   markeredgecolor=SURFACE, markeredgewidth=1.4, zorder=4)
        if abs(rb - ra) < 0.02:
            right.annotate("unchanged", (ra, i), xytext=(0, 13),
                           textcoords="offset points", ha="center",
                           fontsize=8.5, color=MUTED)
    right.set_yticks(y)
    right.set_yticklabels([LABELS[n] for n in names], fontsize=9.5, color=INK_2)
    right.set_xlabel("simulated value ÷ real value   (1.0 = matches reality)",
                     color=INK_2, fontsize=10)
    right.set_title("Simulator moving toward the real measurement",
                    color=INK, fontsize=12, pad=10, loc="left")
    style_axes(right)
    right.set_ylim(-0.6, len(names) - 0.4)
    right.annotate("real ADS-B", (1.0, -0.45), xytext=(6, 0),
                   textcoords="offset points", fontsize=9, color=INK_2,
                   va="center")

    caption = (
        "Generated by scripts/plot_phase5_validation.py from docs/benign_validation_uncalibrated.json and docs/benign_validation.json — not hand-drawn.\n"
        "Real reference: 600 civilian ADS-B tracks (OpenSky Network). The uncalibrated simulator flew PERFECTLY straight and level — heading change 0.000 deg/s\n"
        "and climb angle 0.000 deg — which no real aircraft does. Calibrated drift fixed both. Speed CV did NOT improve: that gap is caused entirely by the\n"
        "deliberate 'dwell' behaviour added to create class ambiguity (0.718 with dwell vs 0.017 without, real 0.086), and is documented rather than removed.\n"
        "This chart shows the ADS-B DRIFT CALIBRATION. The separate feature-extractor fix is shown in the OOD figure. Only the benign/civilian class is grounded\n"
        "against real data; the adversarial classes remain entirely synthetic."
    )
    fig.text(0.008, -0.10, caption, fontsize=8.2, color=MUTED, ha="left", va="top")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"-> {out}")


def ood_figure(sweep: dict, out: Path) -> None:
    order = ["variability", "duration", "geometry", "noise", "all"]
    order = [k for k in order if k in sweep["factors"]]
    labels = {"variability": "behavioural\nvariability", "duration": "duration",
              "geometry": "site geometry", "noise": "observation\nnoise",
              "all": "ALL combined"}
    absolute = [sweep["factors"][k]["absolute"]["ood_accuracy"] for k in order]
    scaled = [sweep["factors"][k]["scale_invariant"]["ood_accuracy"] for k in order]
    in_dist = sweep["in_distribution_accuracy"]
    chance = sweep["chance_accuracy"]
    y = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    fig.patch.set_facecolor(SURFACE)

    height = 0.34
    ax.barh(y + height / 2 + 0.02, absolute, height, color=BEFORE,
            label="absolute distance features", edgecolor=SURFACE, linewidth=1.5)
    ax.barh(y - height / 2 - 0.02, scaled, height, color=AFTER,
            label="scale-invariant features", edgecolor=SURFACE, linewidth=1.5)
    for i, (va, vs) in enumerate(zip(absolute, scaled)):
        ax.annotate(f"{va:.3f}", (va, i + height / 2 + 0.02), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK_2)
        ax.annotate(f"{vs:.3f}", (vs, i - height / 2 - 0.02), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK_2)

    ax.axvline(in_dist, color=MUTED, linewidth=1.4, linestyle=(0, (5, 3)), zorder=1)
    ax.axvline(chance, color=MUTED, linewidth=1.4, linestyle=(0, (2, 2)), zorder=1)
    # Reference labels ride just under the axes so they cannot collide with the
    # bars or their value labels.
    # Inside the top of the axes: the shortest bars are on the top row, so the
    # space right of them is free, and below the axes collided with the x label.
    ax.annotate(f"in-distribution {in_dist:.3f}", xy=(in_dist, 0.985),
                xycoords=("data", "axes fraction"), xytext=(-6, 0),
                textcoords="offset points", fontsize=9, color=INK_2,
                ha="right", va="top")
    ax.annotate(f"chance {chance:.2f}", xy=(chance, 0.985),
                xycoords=("data", "axes fraction"), xytext=(6, 0),
                textcoords="offset points", fontsize=9, color=INK_2,
                ha="left", va="top")

    ax.set_yticks(y)
    ax.set_yticklabels([labels[k] for k in order], fontsize=9.5, color=INK_2)
    ax.set_xlabel("baseline accuracy on the SHIFTED dataset", color=INK_2, fontsize=10)
    ax.set_title("Separability collapses when the simulator's own parameters move",
                 color=INK, fontsize=12.5, pad=34, loc="left")
    ax.set_xlim(0, 1.12)
    ax.set_ylim(-0.65, len(order) - 0.35)
    style_axes(ax)
    # Legend above the plot: every row's bars reach far enough right that any
    # in-axes position collided with data or its labels.
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK_2, ncol=2,
              loc="lower left", bbox_to_anchor=(0.0, 1.005))

    caption = (
        "Generated by scripts/plot_phase5_validation.py from docs/ood_robustness.json (scripts/ood_robustness_sweep.py) — not hand-drawn.\n"
        "The trivial 8-feature baseline is trained on the default generator and tested on datasets built with DIFFERENT simulator parameters, one factor at a time.\n"
        "Perfectly separable in-distribution, near chance once the parameters move — so separability depends on the exact settings, not on anything robust.\n"
        "Observation noise is the worst single factor, and it is the parameter most likely to differ in a real deployment. Normalizing distances by the site's\n"
        "protected radius recovers most of the geometry fragility but not the noise. This tests robustness WITHIN the simulated world only: it says nothing\n"
        "about real drone behaviour."
    )
    fig.text(0.008, -0.08, caption, fontsize=8.2, color=MUTED, ha="left", va="top")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"-> {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", default="docs/benign_validation_uncalibrated.json")
    parser.add_argument("--after", default="docs/benign_validation.json")
    parser.add_argument("--ood", default="docs/ood_robustness.json")
    parser.add_argument("--out-dir", default="docs/img")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    for path in (args.before, args.after):
        if not Path(path).exists():
            print(f"ERROR: {path} not found -- run scripts/validate_benign_class.py")
            return 1
    calibration_figure(json.loads(Path(args.before).read_text()),
                       json.loads(Path(args.after).read_text()),
                       out_dir / "phase5_calibration.png")

    if Path(args.ood).exists():
        ood_figure(json.loads(Path(args.ood).read_text()),
                   out_dir / "phase5_ood.png")
    else:
        print(f"NOTE: {args.ood} not found -- run scripts/ood_robustness_sweep.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
