"""One figure, two panels, from the JSON written by run_campaign.py.

    ./run_experiments.sh          # produces results/*.json
    python plot_results.py        # produces figures/experiments.png

Three campaigns compared on what they spent *and* on the surrogate they came
back with, since spending less only counts if the goal was still reached.
Each bar is the mean of the repeats.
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
# results/ holds one JSON per run; runs/ is the learners' own pickle state.
RESULTS = HERE / "results"
FIGS = HERE / "figures"

GOAL = "#2a78d6"
BASELINE = "#6250d6"
UNBOUNDED = "#eb6834"
GRID = "#d9d9d9"

#: The three campaigns, in the order they are drawn, with the colour of each.
CAMPAIGNS = [
    ("goal", "AuCaM:\ngoal set", GOAL),
    ("single-batch", "single batch,\nthen stop", BASELINE),
    ("unbounded", "no goal: keeps\nlaunching until\nthe budget is gone", UNBOUNDED),
]

#: Settings that describe the problem.  Every run of a sweep shares these, so
#: runs that disagree come from different sweeps and must not be averaged.
SIGNATURE = ("n_labeled", "max_iter", "noise", "mse_threshold")

_first: dict = {}

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "text.color": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def load_runs(name: str) -> list[dict]:
    """Every repeat of one campaign, refusing a mixed sweep.

    results/ is keyed by filename, so a run left over from older settings
    would otherwise be averaged in without a word.
    """
    paths = sorted(RESULTS.glob(f"{name}-r*.json"))
    if not paths:
        print(f"missing {name} — run ./run_experiments.sh first", file=sys.stderr)
        return []

    runs = []
    for path in paths:
        run = json.loads(path.read_text())
        sig = tuple(run.get(k) for k in SIGNATURE)
        if not _first:
            _first.update(sig=sig, file=path.name)
        elif sig != _first["sig"]:

            def show(values):
                return ", ".join(f"{k}={v}" for k, v in zip(SIGNATURE, values, strict=True))

            print(
                "results/ holds runs from more than one configuration:\n"
                f"  {_first['file']:20} {show(_first['sig'])}\n"
                f"  {path.name:20} {show(sig)}\n"
                "Rerun ./run_experiments.sh, which archives the old sweep first.",
                file=sys.stderr,
            )
            return []
        runs.append(run)
    return runs


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def cpu_hours(runs: list[dict]) -> float:
    return mean([float(r.get("spent", {}).get("cpu_hours") or 0.0) for r in runs])


def best_mse(runs: list[dict]) -> float:
    """Best surrogate the campaign came back with, in units of 1e-5."""
    return mean([float(r.get("summary", {}).get("best_mse") or 0.0) for r in runs]) * 1e5


def asked_for(runs_by_campaign: dict[str, list[dict]]) -> float:
    """The threshold the campaign was set, in the same units as best_mse."""
    for runs in runs_by_campaign.values():
        for run in runs:
            if run.get("mse_threshold"):
                return float(run["mse_threshold"]) * 1e5
    return 0.0


PANELS = [
    {
        "title": "What it spent",
        "metric": cpu_hours,
        "ylabel": "CPU-hours",
        "fmt": "{:.3f}",
        "compare": True,
    },
    {
        # Not "lower is better".  The campaign was asked for a surrogate under
        # a stated bar; going further is work nobody asked for, and the left
        # panel is what it cost.  So this panel shows the threshold and where each
        # campaign stopped relative to it, and does not rank them.
        "title": "What it came back with",
        "metric": best_mse,
        "ylabel": "Best MSE  (×10⁻⁵)",
        "fmt": "{:.1f}",
        "bar_line": True,
        "compare": False,
    },
]


def panel(ax, spec: dict, runs_by_campaign: dict[str, list[dict]]) -> None:
    values = [spec["metric"](runs_by_campaign[name]) for name, _, _ in CAMPAIGNS]
    show_bar = spec.get("bar_line", False)
    bar_line = asked_for(runs_by_campaign) if show_bar else 0.0
    top = max([*values, bar_line]) or 1.0

    for x, ((_, _label, colour), value) in enumerate(zip(CAMPAIGNS, values, strict=True)):
        ax.bar(x, value, 0.6, color=colour)
        ax.text(x, value + top * 0.025, spec["fmt"].format(value), ha="center", va="bottom")

    if spec["compare"]:
        # The comparison is against the single-batch campaign — what you get without
        # campaign manager at all.
        base = values[1]
        if base > 0:
            for x, value in ((0, values[0]), (2, values[2])):
                delta = (value / base - 1) * 100
                ax.text(
                    x,
                    top * 1.17,
                    f"{delta:+.0f}%",
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color=GOAL if delta < 0 else UNBOUNDED,
                )

    if show_bar and bar_line:
        # Shade what the campaign would *not* have accepted, so a bar sitting
        # under the line reads as having delivered rather than as being small.
        ax.axhspan(bar_line, top * 1.3, color="#f2f2f2", zorder=0)
        ax.axhline(bar_line, color="#444444", linestyle="--", linewidth=1.2)
        ax.text(
            len(CAMPAIGNS) - 0.55,
            bar_line + top * 0.03,
            f"above this line the goal is not met  ({bar_line:.0f})",
            ha="right",
            va="bottom",
            fontsize=9,
            color="#444444",
        )

    ax.set_title(spec["title"], loc="left", fontweight="bold", pad=16)
    ax.set_ylabel(spec["ylabel"])
    ax.set_xticks(range(len(CAMPAIGNS)))
    ax.set_xticklabels([label for _, label, _ in CAMPAIGNS], fontsize=9)
    ax.set_ylim(0, top * 1.3)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def figure_all() -> None:
    runs_by_campaign = {name: load_runs(name) for name, _, _ in CAMPAIGNS}
    if not all(runs_by_campaign.values()):
        return

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8))
    for ax, spec in zip(axes, PANELS, strict=True):
        panel(ax, spec, runs_by_campaign)

    fig.suptitle(
        "What a campaign goal is worth on a ROSE campaign",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.91))
    FIGS.mkdir(exist_ok=True)
    out = FIGS / "experiments.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    figure_all()


if __name__ == "__main__":
    main()
