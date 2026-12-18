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
from matplotlib.patches import Patch

#: The ladder, in order, with what each rung adds.
#: Labels name the CONTROLLER setting only; the scheduling policy is carried by
#: colour (see `colors` in draw), which keeps six labels from colliding.
RUNGS = [
    ("none", "no\ncontroller"),
    ("cancel", "cancel"),
    ("controller", "cancel\n+ finish"),
    ("scheduler", "no\ncontroller"),
    ("both_cancel", "cancel"),
    ("both", "cancel\n+ finish"),
]

BASE = "#257de0"  # categorical slot 1
ADDED = "#f47230"  # categorical slot 2
#: One colour per workflow type. Slots 1-3 of the validated palette, which are
#: the three that clear the all-pairs separation checks in both modes.
TYPES = {"high_yield": "#257de0", "marginal": "#f47230", "dead_end": "#00b894"}
TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#ededed", "#d4d4d4"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 8.5,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": AXIS,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titlesize": 10.5,
        "legend.frameon": False,
    }
)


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
    return (statistics.fmean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)


def _clean(ax, axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)


def _by_type(records, field):
    """Mean per workflow type of `completed`, `cancelled`, or good designs."""
    out = {}
    for t in TYPES:
        vals = []
        for r in records:
            if field == "good":
                vals.append((r.get("by_type", {}).get(t) or {}).get("n", 0) or 0)
            else:
                vals.append((r.get(field) or {}).get(t, 0) or 0)
        out[t] = statistics.fmean(vals) if vals else 0.0
    return out


def draw(runs: dict[str, list[dict]], out: pathlib.Path) -> None:
    present = [(k, label) for k, label in RUNGS if runs.get(k)]
    if not present:
        raise SystemExit("no results found - run ./run_experiments.sh first")

    labels = [lab for _, lab in present]
    good = [_stat(runs[k], "good_designs") for k, _ in present]
    x = list(range(len(present)))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    ax1, ax2, ax3 = axes

    # ── what came back ───────────────────────────────────────────────────────
    means = [m or 0.0 for m, _ in good]
    errs = [s for _, s in good]
    # Coloured by SCHEDULING POLICY, not by "baseline vs addition": the result
    # is that the three bandit arms stand well above the three even-split ones
    # and the controller setting moves nothing within either group.
    _bandit = {"scheduler", "both_cancel", "both"}
    colors = [ADDED if k in _bandit else BASE for k, _ in present]
    ax1.bar(
        x,
        means,
        yerr=errs,
        width=0.6,
        color=colors,
        zorder=3,
        error_kw=dict(ecolor=MUTED, lw=1, capsize=4),
    )
    for i, (m, s) in enumerate(good):
        if m is not None:
            ax1.text(
                i,
                m + (s or 0) + max(means) * 0.025,
                f"{m:.0f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=TEXT,
                fontweight="bold",
            )
    ax1.set_xticks(x, labels)
    ax1.set_ylabel("good designs returned")
    ax1.set_ylim(0, max(m + e for m, e in zip(means, errs, strict=True)) * 1.3)
    _clean(ax1)
    ax1.set_title("What came back", loc="left", fontweight="bold", pad=24)
    ax1.legend(
        handles=[
            Patch(facecolor=BASE, label="even split"),
            Patch(facecolor=ADDED, label="bandit scheduler"),
        ],
        loc="upper left",
        fontsize=8.5,
        labelcolor=TEXT,
    )
    ax1.text(
        0,
        1.015,
        "same budget in every arm; mean of the repeats, 1 s.d.",
        transform=ax1.transAxes,
        color=MUTED,
        fontsize=8.5,
        va="bottom",
    )

    # ── where the budget went, and what was killed ───────────────────────────
    for ax, field, title, sub in (
        (
            ax2,
            "completed",
            "Where the budget went",
            "workflows run, by type - the controller's savings are re-spent HERE",
        ),
        (ax3, "cancelled", "What the controller killed", "workflows cancelled, by type"),
    ):
        bottoms = [0.0] * len(present)
        for t, colour in TYPES.items():
            vals = [_by_type(runs[k], field)[t] for k, _ in present]
            ax.bar(
                x,
                vals,
                width=0.6,
                bottom=bottoms,
                color=colour,
                zorder=3,
                label=t.replace("_", " "),
                edgecolor="white",
                linewidth=1.5,
            )
            for i, v in enumerate(vals):
                if v >= 1.0:
                    ax.text(
                        i,
                        bottoms[i] + v / 2,
                        f"{v:.0f}",
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        color="white",
                        fontweight="bold",
                    )
            bottoms = [b + v for b, v in zip(bottoms, vals, strict=True)]
        ax.set_xticks(x, labels)
        ax.set_ylabel("workflows")
        ax.set_ylim(0, max(bottoms) * 1.22 if max(bottoms) else 1)
        ax.legend(loc="upper left", fontsize=8.5)
        _clean(ax)
        ax.set_title(title, loc="left", fontweight="bold", pad=24)
        ax.text(0, 1.015, sub, transform=ax.transAxes, color=MUTED, fontsize=8.5, va="bottom")

    fig.suptitle(
        "Two AuCaM capabilities on an IMPRESS-A campaign, at a fixed budget",
        x=0.005,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.005,
        0.925,
        "Mock tools: these are behaviours, not measurements - see README.",
        ha="left",
        fontsize=8.5,
        color=MUTED,
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.88])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")

    print(f"\n{'arm':<30}{'designs':>10}{'runs':>7}{'cancelled':>11}   by type (runs/designs)")
    for (k, label), (m, _sd) in zip(present, good, strict=True):
        comp, canc, g = (_by_type(runs[k], f) for f in ("completed", "cancelled", "good"))
        detail = "  ".join(f"{t[:4]}={comp[t]:.0f}/{g[t]:.0f}" for t in TYPES)
        # Prefix the scheduling policy: the label names only the controller
        # setting (colour carries the policy in the figure), so without this the
        # text table prints "no controller" twice and cannot be read.
        policy = "bandit" if k in ("scheduler", "both_cancel", "both") else "even  "
        label = f"{policy}  {label.replace(chr(10), ' ')}"
        print(
            f"{label[:29]:<30}{(f'{m:.1f}' if m else '-'):>10}"
            f"{sum(comp.values()):>7.0f}{sum(canc.values()):>11.0f}   {detail}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures/ladder.png")
    args = ap.parse_args()
    draw(load(pathlib.Path(args.results)), pathlib.Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
