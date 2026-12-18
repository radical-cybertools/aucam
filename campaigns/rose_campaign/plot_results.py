"""One figure, four panels, from the JSON written by run_rose_baseline.py and run_campaign.py.

    ./run_experiments.sh          # produces results/*.json
    python plot_results.py        # produces figures/experiments.png

Four ways to run the same campaign — the same targets, capacity, learners
and per-learner max_iter — compared on what they delivered and what it cost.
A target counts as delivered only if the surrogate the arm returned for it
passes the same validation in every arm.  Each bar is the mean over the
repeats, with one standard deviation across them.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGS = HERE / "figures"

#: The arms, in the order they are drawn: name, label, colour.
ARMS = [
    ("rose", "ROSE alone\nstatic split", "#6250d6"),
    ("campaign-controller", "AuCaM\ncontroller\nkills", "#7fb2ea"),
    ("campaign-bandit", "AuCaM\nbandit\nsizes", "#4a94e0"),
    ("campaign-both", "AuCaM\nbandit +\ncontroller", "#1f62b8"),
]

#: Settings that describe the problem.  Every run of a sweep shares these, so
#: runs that disagree come from different sweeps and must not be averaged.
SIGNATURE = ("targets", "max_iter", "n_labeled", "criterion_noise", "capacity", "sim_seconds")

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def load_runs() -> dict[str, list[dict]]:
    """Every repeat of every arm, refusing a mixed sweep."""
    runs: dict[str, list[dict]] = {}
    first: tuple | None = None
    for name, _, _ in ARMS:
        for path in sorted(RESULTS.glob(f"{name}-r*.json")):
            run = json.loads(path.read_text())
            sig = json.dumps([run.get(k) for k in SIGNATURE], sort_keys=True)
            if first is None:
                first = (sig, path.name)
            elif sig != first[0]:
                sys.exit(
                    f"results/ mixes configurations ({first[1]} vs {path.name}); "
                    "rerun ./run_experiments.sh, which archives the old sweep first"
                )
            runs.setdefault(name, []).append(run)
    return runs


def delivered(run: dict) -> int:
    return sum(bool(v) for v in (run.get("summary", {}).get("delivered") or {}).values())


def cpu_hours(run: dict) -> float:
    return float(run.get("spent", {}).get("cpu_hours") or 0.0)


def wall_seconds(run: dict) -> float:
    return float(run.get("wall_s") or 0.0)


def simulations(run: dict) -> float:
    """Points labelled by the simulation, over every learner of the run."""
    return float(sum(w.get("new_labels") or 0 for w in run.get("workflows", [])))


def wasted(run: dict) -> float:
    """Simulations run by learners that delivered nothing: every learner's,
    minus those of the learner whose surrogate passed, per target."""
    winners = {}
    for e in run.get("events", []):
        if e.get("event") == "validation" and e.get("passed"):
            winners.setdefault(e["target"], e.get("strategy"))
    useful = sum(
        w.get("new_labels") or 0
        for w in run.get("workflows", [])
        if w.get("target") in winners and w.get("strategy") == winners[w["target"]]
    )
    return simulations(run) - useful


PANELS = [
    ("Targets delivered, validated", "targets", delivered, "{:.1f}"),
    ("CPU-hours spent", "cpu-h", cpu_hours, "{:.3f}"),
    (
        "Simulations run",
        "points labelled\n(hatched: by learners that delivered nothing)",
        simulations,
        "{:.0f}",
    ),
    ("Time to all targets", "seconds", wall_seconds, "{:.0f}"),
]


def main() -> None:
    runs = load_runs()
    arms = [a for a in ARMS if runs.get(a[0])]
    if not arms:
        sys.exit("no results — run ./run_experiments.sh first")
    n_targets = max(len(r.get("targets") or []) for rs in runs.values() for r in rs)

    fig, axes = plt.subplots(1, len(PANELS), figsize=(1.2 * len(arms) * len(PANELS) + 2, 4.8))
    for ax, (title, unit, fn, fmt) in zip(axes, PANELS, strict=True):
        for x, (name, _, colour) in enumerate(arms):
            values = [fn(r) for r in runs[name]]
            m = statistics.fmean(values)
            sd = statistics.stdev(values) if len(values) > 1 else 0.0
            if fn is simulations:
                # Stacked: what the delivering learners ran, then the waste.
                w = statistics.fmean(wasted(r) for r in runs[name])
                ax.bar(x, m - w, 0.62, color=colour)
                ax.bar(
                    x,
                    w,
                    0.62,
                    bottom=m - w,
                    color=colour,
                    alpha=0.35,
                    hatch="//",
                    edgecolor=colour,
                    yerr=sd,
                    capsize=4,
                    ecolor="#333333",
                )
                ax.text(x, m + sd, " " + fmt.format(m), ha="center", va="bottom", fontsize=9)
                ax.text(x, m - w / 2, f"{w:.0f}\nwasted", ha="center", va="center", fontsize=8)
                continue
            ax.bar(x, m, 0.62, color=colour, yerr=sd, capsize=4, ecolor="#333333")
            ax.text(x, m + sd, " " + fmt.format(m), ha="center", va="bottom", fontsize=9)
        if fn is delivered:
            ax.axhline(n_targets, color="#444444", lw=1, ls="--")
            ax.set_ylim(0, n_targets * 1.18)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(unit)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([label for _, label, _ in arms], fontsize=8)
        ax.grid(axis="y", color="#e2e2e2")
        ax.set_axisbelow(True)

    reps = ", ".join(f"{name} ×{len(runs[name])}" for name, _, _ in arms)
    fig.suptitle(
        f"{n_targets} validated surrogates on one allocation — mean ± sd over repeats ({reps})",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    out = FIGS / "experiments.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
