#!/usr/bin/env python3
"""The capability ladder, as one figure.

Reads the records `run_campaign.py --results-out` wrote into `results/` and
draws what each rung of AuCaM costs and what it came back with.  Nothing is
recomputed here and nothing is simulated: every value is a number a campaign
reported about itself.

    python plot_results.py                 # results/ -> figures/ladder.png
    python plot_results.py --results DIR --out FILE

Read the figure left to right: the left panel is the price, the right panel is
the product.  A rung only counts if its bar on the right is still standing.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

#: The ladder, in order, with what each rung adds.
RUNGS = [
    ("none",     "IMPRESS-A alone"),
    ("prune",    "+ prune flat runs"),
    ("steer",    "+ steer away from types that don't pay"),
    ("allocate", "+ allocate by measured yield"),
    ("adapt",    "+ campaign-set deadline"),
]

BASE  = "#257de0"   # categorical slot 1
ADDED = "#f47230"   # categorical slot 2
TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#ededed", "#d4d4d4"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.size": 9, "font.family": "DejaVu Sans",
    "axes.edgecolor": AXIS, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlesize": 10.5, "legend.frameon": False,
})


def load(results: pathlib.Path) -> dict[str, list[dict]]:
    """Every record, grouped by rung.  A rung with no runs is simply absent."""
    runs: dict[str, list[dict]] = {}
    for path in sorted(results.glob("*.json")):
        try:
            rec = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        rung = rec.get("rung") or path.stem.split("-r")[0]
        runs.setdefault(rung, []).append(rec)
    return runs


def _stat(records: list[dict], key: str) -> tuple[float | None, float]:
    """Mean and standard deviation over the runs that reported `key`."""
    vals = [r[key] for r in records if r.get(key) is not None]
    if not vals:
        return None, 0.0
    return (statistics.fmean(vals),
            statistics.stdev(vals) if len(vals) > 1 else 0.0)


def _clean(ax, axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)


def draw(runs: dict[str, list[dict]], out: pathlib.Path) -> None:
    present = [(k, label) for k, label in RUNGS if runs.get(k)]
    if not present:
        raise SystemExit("no results found - run ./run_experiments.sh first")

    labels = [label for _, label in present]
    cost   = [_stat(runs[k], "gpu_hours")   for k, _ in present]
    qual   = [_stat(runs[k], "best_quality") for k, _ in present]
    good   = [_stat(runs[k], "good_designs") for k, _ in present]
    n      = [len(runs[k]) for k, _ in present]
    goals  = [g for g, _ in (_stat(runs[k], "good_designs") for k, _ in present) if g]
    goal_n = min(goals) if goals else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))
    x = range(len(present))
    colors = [BASE] + [ADDED] * (len(present) - 1)

    # ── price ────────────────────────────────────────────────────────────────
    means = [m or 0.0 for m, _ in cost]
    errs  = [s for _, s in cost]
    ax1.bar(x, means, yerr=errs, width=0.6, color=colors, zorder=3,
            error_kw=dict(ecolor=MUTED, lw=1, capsize=4))
    base = means[0] or None
    for i, (m, s) in enumerate(cost):
        if m is None:
            continue
        note = f"{m:,.3f}"
        if base and i and base > 0:
            note += f"\n{m / base:.2f}x" if m else ""
        ax1.text(i, m + (max(means) * 0.02) + (s or 0), note, ha="center",
                 va="bottom", fontsize=8.5, color=TEXT, fontweight="bold")
    ax1.set_xticks(list(x), labels, rotation=18, ha="right")
    ax1.set_ylabel("gpu-hours")
    ax1.set_ylim(0, max(m + e for m, e in zip(means, errs)) * 1.22)
    _clean(ax1)
    ax1.set_title("What the campaign cost", loc="left", fontweight="bold", pad=22)
    ax1.text(0, 1.015, f"mean of {min(n)}-{max(n)} repeats, one standard deviation",
             transform=ax1.transAxes, color=MUTED, fontsize=8.5, va="bottom")

    # ── product ──────────────────────────────────────────────────────────────
    qmeans = [m or 0.0 for m, _ in qual]
    qerrs  = [s for _, s in qual]
    ax2.bar(x, qmeans, yerr=qerrs, width=0.6, color=colors, zorder=3,
            error_kw=dict(ecolor=MUTED, lw=1, capsize=4))
    for i, ((m, s), (g, _)) in enumerate(zip(qual, good)):
        if m is None:
            continue
        ax2.text(i, m + 0.02 + (s or 0),
                 f"{m:.3f}" + (f"\n{g:.0f} good" if g is not None else ""),
                 ha="center", va="bottom", fontsize=8.5, color=TEXT, fontweight="bold")
    ax2.set_xticks(list(x), labels, rotation=18, ha="right")
    ax2.set_ylabel("best design quality")
    ax2.set_ylim(0, max(1.0, max(m + e for m, e in zip(qmeans, qerrs)) * 1.25))
    # The goal the campaign was asked for: a rung only counts if it got there.
    if goal_n:
        ax2.axhline(0, color=MUTED, lw=0)  # keep the y-range as set
        ax2.text(len(present) - 0.5, ax2.get_ylim()[1] * 0.96,
                 f"every rung delivered its {goal_n:.0f} good designs",
                 ha="right", va="top", fontsize=8.5, color=MUTED)
    _clean(ax2)
    ax2.set_title("What it came back with", loc="left", fontweight="bold", pad=22)
    ax2.text(0, 1.015,
             "0 is exactly at the objectives' bars, 1 is perfect - a pass mark, not a ranking",
             transform=ax2.transAxes, color=MUTED, fontsize=8.5, va="bottom")

    fig.suptitle("What each AuCaM capability adds to an IMPRESS-A campaign",
                 x=0.006, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.006, 0.935,
             "Each rung is the one before it plus one capability. Mock tools: these are "
             "behaviours, not measurements - see README.",
             ha="left", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.01, 1, 0.9])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")

    print(f"\n{'rung':<22}{'gpu-hours':>14}{'best quality':>16}{'good':>8}{'n':>4}")
    for (k, label), (c, cs), (q, _), (g, _), count in zip(present, cost, qual, good, n):
        print(f"{label:<22}{(f'{c:.3f}' if c is not None else 'n/a'):>14}"
              f"{(f'{q:.3f}' if q is not None else 'n/a'):>16}"
              f"{(f'{g:.0f}' if g is not None else '-'):>8}{count:>4}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures/ladder.png")
    args = ap.parse_args()
    draw(load(pathlib.Path(args.results)), pathlib.Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
