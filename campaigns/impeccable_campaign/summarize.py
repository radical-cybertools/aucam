"""Tabulate run_experiments.sh: one row per arm and CPU count, means ± SD over seeds.

    python summarize.py results

leads   targets that reached a confirmed lead, of targets x seeds -- the result
runs    seeds where every target reached one
units   IMPECCABLE budget units spent, of the targets x 120 available
time    seconds from the first launch to the last target's first lead (only
        where every target reached one, so it compares like with like)
cpu-h   AuCaM's charged cpu-hours, whole run
fg      compounds taken into fg; cut: fg runs the controller cancelled
false   targets whose lead's hidden true dG is above the line

The second table pairs every arm against the baseline on the seeds the
baseline finished, because the first table's time column averages different
seeds for different arms: an arm that finishes the hard seeds too is timed on
runs the others never completed.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ORDER = ("split", "pool", "flood", "steer", "rank0", "rank", "full")

#: Run, but not shown.  Both are measured and both earn a sentence in the
#: README rather than a row.  `rank` is `rank0` plus cancelling a hopeless
#: `fg` run, which moves no target on any seed at any CPU count.  `full` is
#: `rank0` plus this directory's scheduling policy, which ties `rank0` on
#: targets, campaigns and units at every CPU count and loses to it on `fg`
#: runs; its one advantage is wall time, and wall time here is tasks sleeping
#: a mock duration, so the campaign does not claim it.  `--all` shows both.
HIDDEN = frozenset({"rank", "full"})


def ms(xs, fmt="{:.1f}"):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    s = fmt.format(st.mean(xs))
    return s + (" ± " + fmt.format(st.stdev(xs)) if len(xs) > 1 else "")


def paired(runs, base: str = "split", hide=frozenset()) -> None:
    """Every arm against the baseline, on the seeds the baseline finished.

    The times are averaged over the seeds both finished.
    """
    cpus_list = sorted({c for _, c in runs})
    head = (
        f"{'arm':6s} {'cpus':>4s} {'n':>3s} {'time s':>13s} {'vs base':>8s} "
        f"{'units':>15s} {'vs base':>8s}"
    )
    print(f"paired with '{base}', on the seeds it finished")
    print(head)
    print("-" * len(head))
    for cpus in cpus_list:
        bs = runs.get((base, cpus), {})
        seeds = [s for s, r in bs.items() if r["impeccable"]["goal_met"]]
        if not seeds:
            continue
        for arm in [a for a in ORDER if (a, cpus) in runs and a not in hide] + sorted(
            {a for a, c in runs if c == cpus and a not in ORDER and a not in hide}
        ):
            rs = runs[(arm, cpus)]
            got = [s for s in seeds if s in rs]
            if not got:
                continue
            # Each ratio is over the same seeds on both sides: the hard seeds are
            # slow for every arm, so one the arm did not finish must not count
            # in the baseline's time either.
            both = [s for s in got if rs[s]["impeccable"]["goal_met"]]
            t = [rs[s]["impeccable"]["time_to_goal_s"] for s in both]
            u = [rs[s]["impeccable"]["units_total"] for s in got]
            bt = st.mean([bs[s]["impeccable"]["time_to_goal_s"] for s in both]) if both else None
            bu = st.mean([bs[s]["impeccable"]["units_total"] for s in got])
            # `n` counts the seeds the time column averages, not the seeds
            # compared: an arm that did not finish one of them is timed on
            # fewer, and len(got) would overstate that sample.
            n = str(len(t)) if len(t) == len(got) else f"{len(t)}/{len(got)}"
            print(
                f"{arm:6s} {cpus:4.0f} {n:>3s} {ms(t):>13s} "
                f"{(f'{st.mean(t) / bt:.2f}x' if t else '-'):>8s} "
                f"{ms(u):>15s} {st.mean(u) / bu:7.2f}x"
            )
        print()


def main(argv: list[str]) -> int:
    show_all = "--all" in argv
    argv = [a for a in argv if a != "--all"]
    root = Path(argv[1] if len(argv) > 1 else "results")
    hide = frozenset() if show_all else HIDDEN
    runs: dict[tuple[str, float], dict[int, dict]] = defaultdict(dict)
    for f in sorted(root.glob("*.json")):
        d = json.loads(f.read_text())
        arm = d["name"].split("-c")[0]
        runs[(arm, float(d["cpus"]))][int(d["seed"])] = d
    if not runs:
        print(f"no results in {root}")
        return 1

    head = (
        f"{'arm':6s} {'cpus':>4s} {'n':>2s} {'leads':>9s} {'runs':>6s} {'units':>15s} "
        f"{'time s':>13s} {'cpu-h':>15s} {'fg':>12s} {'cut':>11s} {'false':>5s}"
    )
    print(head)
    print("-" * len(head))
    for cpus in sorted({c for _, c in runs}):
        for arm in [a for a in ORDER if (a, cpus) in runs and a not in hide] + sorted(
            {a for a, c in runs if c == cpus and a not in ORDER and a not in hide}
        ):
            rs = runs[(arm, cpus)]
            imp = [r["impeccable"] for r in rs.values()]
            got = sum(i["targets_with_lead"] for i in imp)
            want = sum(i["targets"] for i in imp)
            met = sum(1 for i in imp if i["goal_met"])
            t = [i["time_to_goal_s"] for i in imp if i["goal_met"]]
            print(
                f"{arm:6s} {cpus:4.0f} {len(rs):2d} {got:3d}/{want:<5d} {met:2d}/{len(rs):<3d} "
                f"{ms([i['units_total'] for i in imp]):>15s} {ms(t):>13s} "
                f"{ms([r['spent'].get('cpu_hours') for r in rs.values()], '{:.4f}'):>15s} "
                f"{ms([i['fg_compounds'] for i in imp]):>12s} "
                f"{ms([i['workflows'].get('fg', {}).get('cut', 0) for i in imp]):>11s} "
                f"{sum(i['false_leads'] for i in imp):5d}"
            )
        print()
    paired(runs, hide=hide)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
