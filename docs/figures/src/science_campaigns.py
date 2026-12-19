#!/usr/bin/env python3
"""The chart in docs/campaigns.md: each science campaign with and without AuCaM.

The numbers are the headline results of the campaigns' own READMEs; update
them here when those change.

    python docs/figures/src/science_campaigns.py    # needs aucam[plotting]
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "science_campaigns.png"
INK, MUTED = "#1f1f1e", "#6b6b68"
WITH, WITHOUT = "#2a78d6", "#8a8a86"

# title, what is measured, without AuCaM, with AuCaM, unit
PANELS = [
    ("IMPECCABLE", "campaigns that reached their goal, of 10\n(more is better)", 4, 9, ""),
    ("IMPRESS", "good designs from the same budget\n(more is better)", 57, 85, ""),
    ("ROSE", "time until all six models are ready\n(less is better)", 493, 240, " s"),
]

plt.rcParams["font.family"] = "DejaVu Sans"
fig, axes = plt.subplots(1, 3, figsize=(10, 2.5), facecolor="white")
for ax, (title, measure, without, with_, unit) in zip(axes, PANELS, strict=True):
    top = max(without, with_)
    ax.barh([1, 0], [without, with_], height=0.46, color=[WITHOUT, WITH])
    for y, value in ((1, without), (0, with_)):
        ax.text(value + top * 0.03, y, f"{value}{unit}", va="center", fontsize=12, color=INK)
    ax.set_yticks([1, 0], ["without", "with AuCaM"] if ax is axes[0] else ["", ""], fontsize=11)
    ax.set_xlim(0, top * 1.28)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xticks([])
    ax.tick_params(length=0, colors=INK)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#c9c9c5")
    ax.text(0, 1.36, title, transform=ax.transAxes, fontsize=13, weight="bold", color=INK)
    ax.text(0, 1.06, measure, transform=ax.transAxes, fontsize=9.5, color=MUTED, linespacing=1.4)
fig.subplots_adjust(left=0.11, right=0.99, top=0.66, bottom=0.04, wspace=0.14)
fig.savefig(OUT, dpi=200)
print(OUT)
