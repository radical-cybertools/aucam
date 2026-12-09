"""One figure, two panels, from the JSON written by run_campaign.py.

    ./run_experiments.sh          # produces results/*.json
    python plot_results.py        # produces figures/experiments.png

Three campaigns compared on what they spent *and* on the surrogate they came
back with, since spending less only counts if the goal was still reached.
Each bar is the mean of the repeats, with an error bar of one standard
deviation across them.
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

#: The campaigns, in the order they are drawn, with the colour of each.
#:
#: The first bar is the one that makes the figure honest: ROSE at full
#: capability, its own stop criterion on at the campaign's threshold, so every
#: learner that converges stops itself.  The AuCaM bars are measured against
#: that, not against a baseline that was given no way to stop.
CAMPAIGNS = [
    ("rose", "ROSE alone\neach learner\nstops itself", BASELINE),
    ("goal", "+ AuCaM goal\nstop all once\none succeeds", GOAL),
]

#: Two arms, deliberately: ROSE at full capability, and the same campaign with
#: a goal that belongs to the campaign rather than to any learner.  Every bar
#: is a claim, and the campaign makes one.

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


def cpu_hours(runs: list[dict]) -> list[float]:
    """One value per repeat, so a bar can carry its spread as well as its mean."""
    return [float(r.get("spent", {}).get("cpu_hours") or 0.0) for r in runs]


def best_mse(runs: list[dict]) -> list[float]:
    """Best surrogate each repeat came back with, in units of 1e-5."""
    return [float(r.get("summary", {}).get("best_mse") or 0.0) * 1e5 for r in runs]


def spread(samples: list[float]) -> float:
    """Standard deviation across repeats; 0 when there is only one."""
    return statistics.stdev(samples) if len(samples) > 1 else 0.0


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
    samples = [spec["metric"](runs_by_campaign[name]) for name, _, _ in CAMPAIGNS]
    values = [mean(s) for s in samples]
    errors = [spread(s) for s in samples]
    show_bar = spec.get("bar_line", False)
    bar_line = asked_for(runs_by_campaign) if show_bar else 0.0
    top = max([*[v + e for v, e in zip(values, errors, strict=True)], bar_line]) or 1.0

    for x, ((_, _label, colour), value, err) in enumerate(
        zip(CAMPAIGNS, values, errors, strict=True)
    ):
        # The spread is the difference between a result and an anecdote: the
        # campaigns draw their data at random and which learner converges first
        # varies, so a gap narrower than the bars either side of it is not a gap.
        ax.bar(
            x,
            value,
            0.6,
            color=colour,
            yerr=err or None,
            capsize=5,
            error_kw={"ecolor": "#333333", "elinewidth": 1.3},
        )
        # Beside the bar rather than above it when the label would otherwise
        # land on the threshold line, which a tall error bar can push it into.
        if show_bar and bar_line and value + err > bar_line * 0.82:
            ax.text(
                x + 0.34,
                value + err,
                spec["fmt"].format(value),
                ha="left",
                va="center",
            )
        else:
            ax.text(
                x,
                value + err + top * 0.025,
                spec["fmt"].format(value),
                ha="center",
                va="bottom",
            )

    if spec["compare"]:
        # Everything is measured against the first bar: ROSE at full capability,
        # its own stop criterion on at the campaign's threshold.  That is the
        # comparison the figure exists to make — a baseline given no way to stop
        # would only measure the threshold, which ROSE has had all along.
        base = values[0]
        if base > 0:
            for x, value in list(enumerate(values))[1:]:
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
        # Left-aligned, because the bar nearest the line is the rightmost one
        # and its value label sits where this text used to.
        ax.text(
            -0.45,
            bar_line + top * 0.03,
            f"above this line the goal is not met  ({bar_line:.0f})",
            ha="left",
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
        "What a campaign goal saves over ROSE stopping each learner itself",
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
