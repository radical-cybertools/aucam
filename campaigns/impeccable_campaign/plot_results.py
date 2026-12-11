"""Figures: how AuCaM gets a lead for every IMPECCABLE target out of the same units.

    python plot_results.py [results] [--out figures] [--cpus 8] [--seed 1]

Reads run_experiments.sh's results/*.json and writes, each with a CSV of the
values it draws beside it:

  01_leads.png        targets that reached a lead, per arm and CPU count
  02_units.png        IMPECCABLE units spent, against the units available
  03_leads_over_time.png  targets with a lead against time, one panel per CPU count
  04_cpu_use.png      CPUs allocated over time by stage, the mini-app vs AuCaM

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
STAGES = {  # stacked, adjacent pairs validated
    "ml1": ("ML1 screen", "#6a4ce2"),
    "dock": ("dock", "#ee7fac"),
    "cg": ("ESMACS-CG", "#f2a600"),
    "fg": ("DDMD + ESMACS-FG", "#008a17"),
}
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "legend.frameon": False,
})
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


def _header(fig, title: str, note: str | None = None, handles=None, ncol: int | None = None) -> None:
    """Title, an optional note, and the legend under them: nothing on the data."""
    fig.text(0.01, 0.985, title, fontsize=11, fontweight="bold", va="top")
    if note:
        fig.text(0.01, 0.945, note, fontsize=8, color=TEXT2, va="top")
    if handles:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.915),
                   ncol=ncol or min(3, len(handles)), fontsize=8.5,
                   handlelength=1.4, columnspacing=1.4)


def _footer(fig, runs) -> None:
    any_run = next(iter(next(iter(runs.values())).values()))
    imp = any_run["impeccable"]
    fig.text(0.01, 0.005,
             f"{imp['targets']} targets x {any_run['impeccable']['units_available'] / imp['targets']:.0f} "
             f"units; a lead is an S3-FG mean <= -10 kcal/mol with SE <= 0.25; "
             f"time_scale {any_run['time_scale']}; synthetic evidence; seeds paired across arms"
             + (f" | {NOTE}" if NOTE else ""),
             fontsize=8, color=TEXT2, fontweight="bold" if NOTE else None)


def _arms(runs, cpus_list) -> list[str]:
    return [a for a in ARMS if any((a, c) in runs for c in cpus_list)]


# ── 1: leads ─────────────────────────────────────────────────────────────────


def fig_leads(runs, out: Path) -> None:
    cpus_list = sorted({c for _, c in runs})
    arms = _arms(runs, cpus_list)
    fig, ax = plt.subplots(figsize=(1.9 * len(cpus_list) + 3.2, 4.6))
    width = 0.8 / len(arms)
    rows = []
    for i, arm in enumerate(arms):
        xs, ys = [], []
        for j, cpus in enumerate(cpus_list):
            rs = runs.get((arm, cpus), {})
            if not rs:
                continue
            imp = [r["impeccable"] for r in rs.values()]
            frac = sum(i_["targets_with_lead"] for i_ in imp) / sum(i_["targets"] for i_ in imp)
            xs.append(j + (i - (len(arms) - 1) / 2) * width)
            ys.append(frac * 100)
            rows.append([arm, cpus, len(rs), round(frac * 100, 1),
                         sum(1 for i_ in imp if i_["goal_met"])])
        ax.bar(xs, ys, width, color=ARMS[arm][1], zorder=2)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.2, f"{y:.0f}", ha="center", fontsize=7.5, color=TEXT2)
    ax.set_xticks(range(len(cpus_list)))
    ax.set_xticklabels([f"{c:.0f} CPUs" for c in cpus_list])
    ax.set_ylabel("targets that reached a lead (%)")
    ax.set_ylim(0, 112)
    ax.axhline(100, color=TEXT2, lw=1, ls=":", zorder=1)
    _header(fig, "A lead for every target, out of the same units",
            "every arm has the same targets, the same stage rules, the same evidence and "
            "the same units; only what AuCaM decides differs",
            [Patch(color=ARMS[a][1], label=ARMS[a][0]) for a in arms], ncol=2)
    _footer(fig, runs)
    fig.tight_layout(rect=(0, 0.02, 1, 0.80))
    fig.savefig(out / "01_leads.png", dpi=160)
    plt.close(fig)
    _csv(out / "01_leads.csv", ["arm", "cpus", "seeds", "leads_pct", "runs_complete"], rows)


# ── 2: units ─────────────────────────────────────────────────────────────────


def fig_units(runs, out: Path) -> None:
    cpus_list = sorted({c for _, c in runs})
    arms = _arms(runs, cpus_list)
    fig, ax = plt.subplots(figsize=(1.9 * len(cpus_list) + 3.2, 4.6))
    width = 0.8 / len(arms)
    rows, avail = [], None
    for i, arm in enumerate(arms):
        xs, ys, es = [], [], []
        for j, cpus in enumerate(cpus_list):
            rs = runs.get((arm, cpus), {})
            if not rs:
                continue
            u = [r["impeccable"]["units_total"] for r in rs.values()]
            avail = avail or next(iter(rs.values()))["impeccable"]["units_available"]
            xs.append(j + (i - (len(arms) - 1) / 2) * width)
            ys.append(st.mean(u))
            es.append(st.stdev(u) if len(u) > 1 else 0.0)
            rows.append([arm, cpus, len(rs), round(st.mean(u), 1)])
        ax.bar(xs, ys, width, yerr=es, color=ARMS[arm][1], zorder=2,
               error_kw={"ecolor": TEXT2, "elinewidth": 0.8, "capsize": 2})
    if avail:
        ax.axhline(avail, color=TEXT2, lw=1, ls=":", zorder=1)
        ax.text(len(cpus_list) - 0.5, avail + 6, "all the units", ha="right",
                fontsize=8, color=TEXT2)
    ax.set_xticks(range(len(cpus_list)))
    ax.set_xticklabels([f"{c:.0f} CPUs" for c in cpus_list])
    ax.set_ylabel("IMPECCABLE units spent")
    _header(fig, "What the campaign spent",
            "an arm at the dotted line spent every unit it had; whether it got the leads "
            "is figure 1",
            [Patch(color=ARMS[a][1], label=ARMS[a][0]) for a in arms], ncol=2)
    _footer(fig, runs)
    fig.tight_layout(rect=(0, 0.02, 1, 0.80))
    fig.savefig(out / "02_units.png", dpi=160)
    plt.close(fig)
    _csv(out / "02_units.csv", ["arm", "cpus", "seeds", "units_mean"], rows)


# ── 3: leads over time ───────────────────────────────────────────────────────


def fig_over_time(runs, out: Path) -> None:
    cpus_list = sorted({c for _, c in runs})
    arms = _arms(runs, cpus_list)
    fig, axes = plt.subplots(1, len(cpus_list), figsize=(3.6 * len(cpus_list), 5.2),
                             sharey=True, squeeze=False)
    rows = []
    for ax, cpus in zip(axes[0], cpus_list):
        n_t = 0
        for arm in arms:
            rs = runs.get((arm, cpus), {})
            if not rs:
                continue
            curves = []
            for seed, r in sorted(rs.items()):
                firsts = sorted(v["t"] for v in r["impeccable"]["first_lead"].values())
                n_t = max(n_t, r["impeccable"]["targets"])
                curves.append(firsts)
                rows += [[arm, cpus, seed, k + 1, round(t, 3)] for k, t in enumerate(firsts)]
            # the mean time at which the k-th target got its lead, over the
            # seeds that got that far
            ys, xs = [], []
            for k in range(n_t):
                got = [c[k] for c in curves if len(c) > k]
                if len(got) == len(curves):  # only where every seed reached it
                    xs.append(st.mean(got))
                    ys.append(k + 1)
            if xs:
                ax.step([0] + xs, [0] + ys, where="post", color=ARMS[arm][1], lw=2)
        ax.set_title(f"{cpus:.0f} CPUs", loc="left")
        ax.set_xlabel("seconds from the first launch")
        if n_t:
            ax.set_yticks(range(n_t + 1))
    axes[0][0].set_ylabel("targets with a lead")
    _header(fig, "When each target got its lead",
            "a line stops where a seed failed to get the next lead, so a short line is a "
            "campaign that did not finish",
            [plt.Line2D([], [], color=ARMS[a][1], lw=2, label=ARMS[a][0]) for a in arms], ncol=2)
    _footer(fig, runs)
    fig.tight_layout(rect=(0, 0.02, 1, 0.76))
    fig.savefig(out / "03_leads_over_time.png", dpi=160)
    plt.close(fig)
    _csv(out / "03_leads_over_time.csv", ["arm", "cpus", "seed", "nth_target", "t_s"], rows)


# ── 4: CPUs over time ────────────────────────────────────────────────────────


def _cpu_profile(run, dt: float = 0.05):
    """CPUs allocated by stage over time, from each workflow's end, run time and CPUs."""
    spans = []
    for w in run["workflows"]:
        cpus = float((w.get("resources") or {}).get("cpus") or 0)
        if cpus and w.get("t_end") is not None and w.get("wall_time_s") is not None:
            spans.append((w["t_end"] - w["wall_time_s"], w["t_end"], w["stage"], cpus))
    t_end = max((s[1] for s in spans), default=0.0)
    n = int(t_end / dt) + 1
    ts = [i * dt for i in range(n)]
    by = {s: [0.0] * n for s in STAGES}
    for a, b, stage, cpus in spans:
        for i in range(max(0, int(a / dt)), min(n, int(b / dt) + 1)):
            if a <= ts[i] < b:
                by[stage][i] += cpus
    return ts, by


def fig_cpus(runs, out: Path, cpus: float, seed: int) -> None:
    arms = [a for a in ("split", "full") if seed in runs.get((a, cpus), {})]
    if not arms:
        return
    fig, axes = plt.subplots(len(arms), 1, figsize=(8.4, 2.5 * len(arms) + 1.4),
                             sharex=True, sharey=True, squeeze=False)
    rows, t_max = [], 0.0
    for ax, arm in zip(axes[:, 0], arms):
        run = runs[(arm, cpus)][seed]
        ts, by = _cpu_profile(run)
        t_max = max(t_max, ts[-1] if ts else 0.0)
        ax.stackplot(ts, [by[s] for s in STAGES],
                     colors=[STAGES[s][1] for s in STAGES], zorder=2)
        ax.axhline(cpus, color=TEXT2, lw=1, ls=":", zorder=3)
        got = run["impeccable"]["targets_with_lead"]
        util = (st.mean([sum(by[s][i] for s in STAGES) for i in range(len(ts))]) / cpus
                if ts else 0.0)
        ax.set_title(f"{ARMS[arm][0]} — {got}/{run['impeccable']['targets']} targets, "
                     f"{run['impeccable']['units_total']:.0f} units, "
                     f"{util:.0%} of capacity allocated", loc="left")
        ax.set_ylabel("CPUs")
        rows += [[arm, round(t, 3)] + [round(by[s][i], 2) for s in STAGES]
                 for i, t in enumerate(ts)]
    axes[-1, 0].set_xlabel("seconds from the first launch")
    axes[-1, 0].set_xlim(0, t_max)
    _header(fig, f"Where the CPUs went — seed {seed}, {cpus:.0f} CPUs",
            "the same target set in both; stacked by stage",
            [Patch(color=c, label=lab) for lab, c in STAGES.values()], ncol=4)
    _footer(fig, runs)
    fig.tight_layout(rect=(0, 0.02, 1, 0.84))
    fig.savefig(out / "04_cpu_use.png", dpi=160)
    plt.close(fig)
    _csv(out / "04_cpu_use.csv", ["arm", "t_s", *STAGES], rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="?", default="results")
    p.add_argument("--out", default="figures")
    p.add_argument("--cpus", type=float, default=8, help="the capacity figure 4 shows")
    p.add_argument("--seed", type=int, default=1, help="the run figure 4 shows")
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
    fig_leads(runs, out)
    fig_units(runs, out)
    fig_over_time(runs, out)
    cpus = a.cpus if any(c == a.cpus for _, c in runs) else sorted({c for _, c in runs})[0]
    fig_cpus(runs, out, cpus, a.seed)
    print(f"figures written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
