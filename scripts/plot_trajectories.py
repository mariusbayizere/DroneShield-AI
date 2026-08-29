#!/usr/bin/env python3
"""Regenerate the Phase 5 trajectory figure from the generated dataset.

# SIMULATION DATA -- not field validated

Nothing is hand-drawn: paths come from `data/sim/trajectories/trajectories.npz`
and the baseline numbers from `docs/trajectory_separability.json`. Same pattern
as `scripts/plot_rf_results.py`.

Usage:
    python scripts/plot_trajectories.py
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
# Validated categorical slots 1-4; colour follows the intent class everywhere.
SERIES = {"transit": "#2a78d6", "surveillance": "#eb6834",
          "approach": "#1baf7a", "evasive": "#eda100"}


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


def figure(data_dir: Path, separability: dict, out: Path, per_class: int = 12) -> None:
    manifest = json.loads((data_dir / "manifest.json").read_text())
    classes = manifest["classes"]
    protected = manifest["scenario"]["protected_radius_m"]
    with np.load(data_dir / "trajectories.npz") as data:
        positions, labels = data["positions"], data["labels"]

    fig, axes = plt.subplots(1, len(classes), figsize=(14.0, 4.0),
                             sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)

    for ax, (index, name) in zip(axes, enumerate(classes)):
        chosen = np.flatnonzero(labels == index)[:per_class]
        for i in chosen:
            ax.plot(positions[i][:, 0], positions[i][:, 1],
                    color=SERIES[name], linewidth=1.0, alpha=0.55)
        ring = plt.Circle((0, 0), protected, fill=False, color=MUTED,
                          linewidth=1.2, linestyle=(0, (4, 3)), zorder=5)
        ax.add_patch(ring)
        ax.plot(0, 0, marker="P", markersize=9, color=INK, zorder=6)
        ax.set_title(name, color=INK, fontsize=11.5, pad=8)
        ax.set_aspect("equal", adjustable="box")
        style_axes(ax)
        ax.set_xlabel("east (m)", color=INK_2, fontsize=9)
    axes[0].set_ylabel("north (m)", color=INK_2, fontsize=9)

    baseline = separability["baseline_accuracy"]
    best_feature = max(separability["single_feature_accuracy"].items(),
                       key=lambda kv: kv[1])
    fig.suptitle(
        f"Simulated intent archetypes — a trivial 8-feature baseline already "
        f"scores {baseline:.4f}",
        color=INK, fontsize=13, x=0.008, ha="left", y=1.06)

    caption = (
        f"SIMULATION DATA — not field validated. Intent classes are AUTHORED ARCHETYPES, not observed behaviour: "
        f"no corpus of real drone\nincursions with adjudicated intent exists for this project. "
        f"{manifest['n_trajectories']} flights, {manifest['scenario']['duration_s']:.0f}s @ "
        f"{manifest['scenario']['sample_rate_hz']:.0f} Hz, behavioural variability "
        f"{manifest.get('behavioural_variability', 1.0)}.\n"
        f"Dashed ring = {protected:.0f} m protected radius; ✚ = the asset. True paths shown (the dataset also stores noisy, gapped tracks).\n"
        f"Single best feature ('{best_feature[0]}') alone scores {best_feature[1]:.4f} against "
        f"{separability['chance_accuracy']:.2f} chance — so Phase 6 has ~{(1 - baseline) * 100:.1f} points of headroom on this data."
    )
    fig.text(0.008, -0.16, caption, fontsize=8.4, color=MUTED, ha="left", va="top")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"-> {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/sim/trajectories")
    parser.add_argument("--separability", default="docs/trajectory_separability.json")
    parser.add_argument("--out", default="docs/img/sim_trajectories.png")
    args = parser.parse_args()

    data_dir = Path(args.data)
    if not (data_dir / "trajectories.npz").exists():
        print(f"ERROR: {data_dir} not found -- run scripts/generate_trajectories.py")
        return 1
    figure(data_dir, json.loads(Path(args.separability).read_text()), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
