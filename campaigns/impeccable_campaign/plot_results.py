"""Figures: how AuCaM gets a lead for every IMPECCABLE target out of the same units.

    python plot_results.py [results] [--out figures] [--cpus 8] [--seed 1]

Reads run_experiments.sh's results/*.json and writes, each with a CSV of the
values it draws beside it:

  01_leads.png        campaigns finished, targets missed, leads per 100 units
  02_units.png        what the fg runs bought: first leads, duplicates, nothing
  03_leads_per_unit.png   targets with a lead against units spent

All three are drawn at one CPU count (``--cpus``, default 4).  Leads and
units barely move with capacity -- ``split`` reaches 33 of 40 targets and
spends 310.5 units at 2, 4 and 8 alike -- so a panel per count drew the same
bars three times.  There is no figure against time: an arm that abandons a
target stops sooner because it gave up, so seconds flatter whoever gives up
first.  The campaign is scored in units, and the wall-clock comparison that
is fair -- the same seeds finished by both arms -- is a table in the README,
not a figure.

Needs matplotlib (pip install matplotlib); the campaign itself does not.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Identity colors: slots of the reference palette that validate as a set
# (all pairs, light mode).  Text stays in text inks, never series colors.
ARMS = {
    "split": ("the mini-app (units per target)", "#f47230"),
    "pool": ("+ one pool of units", "#ee7fac"),
    "flood": ("+ AuCaM launching, everything at once", "#6a4ce2"),
    "steer": ("+ one compound at a time (fixed threshold)", "#f2a600"),
    "rank0": ("+ promotion by P(lead)", "#00b894"),
    "rank": ("+ cancelling an fg run that cannot pay off", "#008a17"),
    "full": ("+ AuCaM scheduler", "#257de0"),
}
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"

#: Figures 1 and 2 put the LADDER on the x axis and keep colour for one
#: binary: the mini-app against everything AuCaM does.  Seven identity hues
#: and a seven-row legend made every bar a colour lookup, and hid the result.
BASE, ADDED = "#257de0", "#f47230"  # categorical slots 1 and 2
#: Short rung labels, two lines, so seven fit on one axis.
SHORT = {
    "split": "mini-app",
    "pool": "+ pool",
    "flood": "+ launch\nall at once",
    "steer": "+ one at\na time",
    "rank0": "+ P(lead)",
    "rank": "+ cancel",
    "full": "+ AuCaM\nscheduler",
}


def _rung_color(arm: str) -> str:
    return BASE if arm == "split" else ADDED


plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "text.color": TEXT,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "legend.frameon": False,
    }
)
NOTE = ""  # --note: stamped on every figure, e.g. where the runs came from


def load(root: Path) -> dict[tuple[str, float], dict[int, dict]]:
    runs: dict[tuple[str, float], dict[int, dict]] = defaultdict(dict)
    for f in sorted(root.glob("*.json")):
        d = json.loads(f.read_text())
        runs[(d["name"].split("-c")[0], float(d["cpus"]))][int(d["seed"])] = d
    return runs


def _csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _header(
    fig,
    title: str,
    note: str | None = None,
    handles=None,
    ncol: int | None = None,
    legend_y: float = 0.915,
) -> None:
    """Title, an optional note, and the legend under them: nothing on the data."""
    fig.text(0.01, 0.985, title, fontsize=11, fontweight="bold", va="top")
    if note:
        fig.text(0.01, 0.945, note, fontsize=8, color=TEXT2, va="top")
    if handles:
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.005, legend_y),
            ncol=ncol or min(3, len(handles)),
            fontsize=8.5,
            handlelength=1.4,
            columnspacing=1.4,
        )


def _footer(fig, runs) -> None:
    any_run = next(iter(next(iter(runs.values())).values()))
    imp = any_run["impeccable"]
    fig.text(
        0.01,
        0.005,
        f"{imp['targets']} targets x {any_run['impeccable']['units_available'] / imp['targets']:.0f} "
        f"units; a lead is an S3-FG mean <= -10 kcal/mol with SE <= 0.25\n"
        f"time_scale {any_run['time_scale']}; synthetic evidence; seeds paired across arms"
        + (f" | {NOTE}" if NOTE else ""),
        fontsize=8,
        color=TEXT2,
        fontweight="bold" if NOTE else None,
    )


#: Run, but not plotted: see HIDDEN in summarize.py.
HIDDEN = frozenset({"rank", "full"})


def _arms(runs, cpus_list) -> list[str]:
    return [a for a in ARMS if a not in HIDDEN and any((a, c) in runs for c in cpus_list)]


# ── 1: leads ─────────────────────────────────────────────────────────────────


def fig_leads(runs, out: Path, cpus: float) -> None:
    """Three rows, hardest test first.

    The goal is a lead for EVERY target, so a campaign that misses one has
    failed however many of the others it landed: that is the top row, and it
    is the row the campaign is scored on.  Counting leads instead buries the
    result -- 33 of 40 against 39 of 40 reads as a rounding error, because 33
    of those 40 are landed by every arm and were never the question.  The
    middle row therefore plots what is MISSING, where the same facts are 7
    against 1.  The bottom row is the rate: same targets, same evidence, same
    4 x 120 units, so leads per 100 units compares the arms with no time axis
    to argue about.
    """
    arms = _arms(runs, [cpus])
    fig, (ax_g, ax_m, ax_r) = plt.subplots(3, 1, figsize=(6.8, 9.6), sharex=True)
    rows = []
    xs, cs = [], []
    gs, ms, rs_ = [], [], []
    n_seed = tot = 0
    for i, arm in enumerate(arms):
        rr = runs.get((arm, cpus), {})
        if not rr:
            continue
        imp = [r["impeccable"] for r in rr.values()]
        got = sum(i_["targets_with_lead"] for i_ in imp)
        tot = max(tot, sum(i_["targets"] for i_ in imp))
        units = sum(i_["units_total"] for i_ in imp)
        done = sum(1 for i_ in imp if i_["goal_met"])
        n_seed = max(n_seed, len(rr))
        xs.append(i)
        cs.append(_rung_color(arm))
        gs.append(done)
        ms.append(sum(i_["targets"] for i_ in imp) - got)
        rs_.append(100.0 * got / units if units else 0.0)
        rows.append(
            [
                arm,
                cpus,
                len(rr),
                done,
                got,
                sum(i_["targets"] for i_ in imp),
                sum(i_["targets"] for i_ in imp) - got,
                round(100.0 * got / units if units else 0.0, 3),
            ]
        )
    panels = (
        (ax_g, gs, "{:.0f}", n_seed, f"campaigns finished (of {n_seed})"),
        (ax_m, ms, "{:.0f}", max(ms) if ms else 1, f"targets left with no lead (of {tot})"),
        (ax_r, rs_, "{:.2f}", max(rs_) if rs_ else 1, "leads per 100 units spent"),
    )
    for ax, vals, fmt, hi, label in panels:
        ax.bar(xs, vals, 0.62, color=cs, zorder=3)
        for x, y in zip(xs, vals, strict=True):
            ax.text(
                x,
                y + hi * 0.02,
                fmt.format(y),
                ha="center",
                va="bottom",
                fontsize=9,
                color=TEXT,
                fontweight="bold",
            )
        ax.set_ylim(0, hi * 1.18)
        ax.set_ylabel(label, fontsize=9.5)
    # the dotted line is every campaign finished; the y label already says of how many
    ax_g.axhline(n_seed, color=TEXT2, lw=1, ls=":", zorder=1)
    ax_r.set_xticks(range(len(arms)))
    ax_r.set_xticklabels([SHORT.get(a, a) for a in arms], fontsize=8)
    _header(
        fig,
        "The goal is a lead for every target, not more leads",
        f"at {cpus:.0f} CPUs.  top: campaigns that got all {tot // n_seed if n_seed else 4}.\n"
        "middle: the same result counted as what is still missing.\n"
        "bottom: leads per unit spent - no time axis to argue about",
        [Patch(color=BASE, label="the mini-app"), Patch(color=ADDED, label="AuCaM")],
        ncol=2,
        legend_y=0.905,
    )
    _footer(fig, runs)
    fig.tight_layout(rect=(0, 0.035, 1, 0.885))
    fig.savefig(out / "01_leads.png", dpi=160)
    plt.close(fig)
    _csv(
        out / "01_leads.csv",
        [
            "arm",
            "cpus",
            "seeds",
            "campaigns_finished",
            "leads",
            "targets",
            "targets_missed",
            "leads_per_100_units",
        ],
        rows,
    )


# ── 2: units ─────────────────────────────────────────────────────────────────


def fig_units(runs, out: Path, cpus: float) -> None:
    """What the expensive stage bought, and what the campaign spent.

    The goal is a lead for EVERY target, so an ``fg`` run has three possible
    ends and only one of them counts: it finds the first lead for a target
    that had none (the result), it finds a second lead for a target already
    solved (a duplicate -- no closer to the goal), or it finds nothing.  Rows
    1 and 2 separate the two kinds of waste, because they have different
    causes: duplicates come from units that cannot move off a solved target,
    empty runs from backing the wrong compound.

    Waste is shaded within each arm's own colour rather than given colours of
    its own: the ladder on the x axis already carries identity, and a third
    hue here would make every bar a colour lookup.
    """
    arms = _arms(runs, [cpus])
    fig, (ax_f, ax_d, ax_u) = plt.subplots(3, 1, figsize=(6.8, 9.6), sharex=True)
    rows = []
    xs, cs, hit, miss, dup, units_mean, units_sd = [], [], [], [], [], [], []
    avail = 0
    for i, arm in enumerate(arms):
        rr = runs.get((arm, cpus), {})
        if not rr:
            continue
        imp = [r["impeccable"] for r in rr.values()]
        fgc = sum(i_["fg_compounds"] for i_ in imp)
        # every lead compound, not just each target's first
        allleads = sum(
            max((e["leads"] for e in (r.get("timeline") or [])), default=0) for r in rr.values()
        )
        first = sum(i_["targets_with_lead"] for i_ in imp)
        us = [i_["units_total"] for i_ in imp]
        avail = max(avail, max(i_["units_available"] for i_ in imp))
        xs.append(i)
        cs.append(_rung_color(arm))
        hit.append(first)
        miss.append(fgc - first)
        dup.append(allleads - first)
        units_mean.append(st.mean(us))
        units_sd.append(st.stdev(us) if len(us) > 1 else 0.0)
        rows.append(
            [
                arm,
                cpus,
                len(rr),
                fgc,
                first,
                allleads - first,
                fgc - allleads,
                round(st.mean(us), 1),
            ]
        )

    # row 1: fg runs, solid where the run found a target's first lead
    ax_f.bar(xs, hit, 0.62, color=cs, zorder=3)
    ax_f.bar(
        xs, miss, 0.62, bottom=hit, color=cs, alpha=0.3, zorder=3, linewidth=2, edgecolor=SURFACE
    )
    top = max(h + m for h, m in zip(hit, miss, strict=True))
    for x, h, m in zip(xs, hit, miss, strict=True):
        ax_f.text(
            x,
            h / 2,
            f"{h:.0f}",
            ha="center",
            va="center",
            fontsize=9,
            color=SURFACE,
            fontweight="bold",
        )
        ax_f.text(
            x,
            h + m + top * 0.02,
            f"{m:.0f} wasted",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=TEXT,
        )
    ax_f.set_ylim(0, top * 1.18)
    ax_f.set_ylabel("fg runs: found a first lead / did not", fontsize=9.5)

    for ax, vals, fmt, label in (
        (ax_d, dup, "{:.0f}", "duplicate leads (a target already solved)"),
        (ax_u, units_mean, "{:.0f}", "IMPECCABLE units spent"),
    ):
        hi = max(vals) if max(vals) else 1
        ax.bar(
            xs,
            vals,
            0.62,
            color=cs,
            zorder=3,
            yerr=units_sd if ax is ax_u else None,
            error_kw=dict(ecolor=TEXT2, lw=1, capsize=3),
        )
        for x, y in zip(xs, vals, strict=True):
            ax.text(
                x,
                y + hi * 0.03,
                fmt.format(y),
                ha="center",
                va="bottom",
                fontsize=9,
                color=TEXT,
                fontweight="bold",
            )
        ax.set_ylabel(label, fontsize=9.5)
        ax.set_ylim(0, hi * 1.2)
    ax_u.axhline(avail, color=TEXT2, lw=1, ls=":", zorder=1)
    ax_u.set_ylim(0, avail * 1.12)
    ax_u.set_xticks(range(len(arms)))
    ax_u.set_xticklabels([SHORT.get(a, a) for a in arms], fontsize=8)
    _header(
        fig,
        "What the expensive stage bought",
        f"at {cpus:.0f} CPUs, summed over the seeds.  top: fg runs, solid where\n"
        "the run found a target's FIRST lead.  middle: leads that landed on a\n"
        "target already solved.  bottom: units spent, against every unit there was",
        [Patch(color=BASE, label="the mini-app"), Patch(color=ADDED, label="AuCaM")],
        ncol=2,
        legend_y=0.905,
    )
    _footer(fig, runs)
    fig.tight_layout(rect=(0, 0.035, 1, 0.885))
    fig.savefig(out / "02_units.png", dpi=160)
    plt.close(fig)
    _csv(
        out / "02_units.csv",
        [
            "arm",
            "cpus",
            "seeds",
            "fg_runs",
            "fg_found_first_lead",
            "duplicate_leads",
            "fg_found_nothing",
            "units_mean",
        ],
        rows,
    )


# ── 3: leads against units spent ────────────────────────────────


def fig_leads_per_unit(runs, out: Path, cpus: float) -> None:
    """Targets delivered against units spent -- the budget is what binds.

    Time is not a fair axis: an arm that abandons a target stops sooner
    because it gave up.  Units are, because every arm is handed the same
    4 x 120 and the campaign ends when they run out.  Whichever curve is
    higher at a given x has more leads for the same spend, and where a curve
    goes flat is where that arm stopped converting budget into leads.

    The curve is exact, not sampled.  ``first_lead[target]["units"]`` is the
    campaign's spend at the moment that target's lead was confirmed, recorded
    by the event itself, so the k-th step of a seed's curve sits at the spend
    that bought the k-th lead.  Reading the same curve off ``timeline``
    instead would sample it per controller tick, which is a clock: at 8 CPUs
    units burn faster between ticks, and the coarser early samples read as a
    worse campaign when nothing about the campaign had changed.
    """
    arms = [a for a in _arms(runs, [cpus]) if a != "flood"]
    fig, ax = plt.subplots(1, 1, figsize=(6.8, 4.9))
    rows, avail = [], 0.0
    grid = [i * 5.0 for i in range(97)]  # 0 .. 480 units
    for arm in arms:
        rr = runs.get((arm, cpus), {})
        if not rr:
            continue
        avail = max(avail, max(r["impeccable"]["units_available"] for r in rr.values()))
        # Each seed: the spend that bought its 1st, 2nd, ... lead.
        spends = [
            sorted(v["units"] for v in r["impeccable"]["first_lead"].values()) for r in rr.values()
        ]
        ys = [st.mean([sum(1 for s in sp if s <= u) for sp in spends]) for u in grid]
        lead = arm in ("split", "rank0")
        ax.plot(
            grid,
            ys,
            color=_rung_color(arm),
            zorder=3 if lead else 2,
            lw=2.4 if lead else 1.0,
            alpha=1.0 if lead else 0.35,
            label=ARMS[arm][0] if lead else None,
        )
        rows += [[arm, cpus, u, round(y, 3)] for u, y in zip(grid, ys, strict=True)]
    ax.axvline(avail, color=TEXT2, lw=1, ls=":", zorder=1)
    ax.set_xlabel("IMPECCABLE units spent")
    ax.set_xlim(0, avail * 1.02)
    ax.set_ylabel("targets with a lead (mean of the seeds)")
    ax.text(avail, 0.06, " all the units", ha="left", va="bottom", fontsize=8.5, color=TEXT2)
    _header(
        fig,
        "Leads for the budget spent",
        f"at {cpus:.0f} CPUs.  the same 4 x 120 units in every arm, so whichever\n"
        "curve is higher has more leads for the same spend; the intermediate\n"
        "rungs are drawn faintly between them",
        [Patch(color=BASE, label="the mini-app"), Patch(color=ADDED, label="AuCaM, steered")],
        ncol=2,
        legend_y=0.855,
    )
    _footer(fig, runs)
    fig.tight_layout(rect=(0, 0.07, 1, 0.80))
    fig.savefig(out / "03_leads_per_unit.png", dpi=160)
    plt.close(fig)
    _csv(out / "03_leads_per_unit.csv", ["arm", "cpus", "units", "targets_with_lead"], rows)


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("results", nargs="?", default="results")
    p.add_argument("--out", default="figures")
    p.add_argument("--cpus", type=float, default=4.0, help="the capacity the figures show")
    p.add_argument("--note", default="", help="text stamped on every figure's footer")
    a = p.parse_args()
    global NOTE
    NOTE = a.note
    runs = load(Path(a.results))
    if not runs:
        print(f"no results in {a.results}")
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cpus = a.cpus if any(c == a.cpus for _, c in runs) else sorted({c for _, c in runs})[0]
    fig_leads(runs, out, cpus)
    fig_units(runs, out, cpus)
    fig_leads_per_unit(runs, out, cpus)
    print(f"figures written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
