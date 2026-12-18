"""Print the numbers the README quotes, from results/*.json.

    python summarize_results.py

Per arm: targets delivered with a validated surrogate, cpu-hours, simulations
(and those wasted, by learners that delivered nothing) and wall time (mean
± sd over repeats), and for each AuCaM policy what it did: learners killed,
validations passed and failed, slices and their sizes.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter

from plot_results import ARMS, RESULTS, cpu_hours, delivered, simulations, wall_seconds, wasted


def ms(values: list[float], fmt: str) -> str:
    m = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{fmt.format(m)} ± {fmt.format(sd)}"


def main() -> None:
    runs = {
        name: [json.loads(p.read_text()) for p in sorted(RESULTS.glob(f"{name}-r*.json"))]
        for name, _, _ in ARMS
    }
    print(
        f"{'arm':22}{'n':>3}  {'delivered':16}{'cpu-hours':18}{'simulations':16}"
        f"{'wasted':16}{'seconds':14}"
    )
    for name, rs in runs.items():
        if not rs:
            continue
        print(
            f"{name:22}{len(rs):>3}  "
            f"{ms([delivered(r) for r in rs], '{:.2f}'):16}"
            f"{ms([cpu_hours(r) for r in rs], '{:.3f}'):18}"
            f"{ms([simulations(r) for r in rs], '{:.0f}'):16}"
            f"{ms([wasted(r) for r in rs], '{:.0f}'):16}"
            f"{ms([wall_seconds(r) for r in rs], '{:.0f}'):14}"
        )

    print("\ntargets not delivered, by arm: (repeat, target, validated mse)")
    for name, rs in runs.items():
        missed = [
            (r["name"], t, (r["summary"].get("val_mse") or {}).get(t))
            for r in rs
            for t, ok in (r["summary"].get("delivered") or {}).items()
            if not ok
        ]
        print(f"  {name:22}{len(missed):>3}  {missed}")

    for name, rs in runs.items():
        if not name.startswith("campaign") or not rs:
            continue
        killed, vals, cpus = Counter(), Counter(), []
        for r in rs:
            for e in r.get("events", []):
                if e["event"] == "kill":
                    killed[f"{e['target']}/{e['strategy']}"] += 1
                if e["event"] == "validation":
                    vals["passed" if e["passed"] else "failed"] += 1
        for r in rs:
            for w in r.get("workflows", []):
                if w["workflow_type"].startswith("learn_"):
                    cpus.append((w.get("resources") or {}).get("cpus", 0))
        print(f"\n{name}, over its repeats:")
        print(f"  killed: {dict(killed)}")
        print(f"  validations: {dict(vals)}")
        if cpus:
            print(f"  slices: {len(cpus)}, cpus per slice {min(cpus)}-{max(cpus)}")
    print("\nrose: validations that failed (it carried on with a stricter criterion):")
    for r in runs.get("rose", []):
        failed = [e["target"] for e in r.get("events", []) if not e.get("passed")]
        if failed:
            print(f"  {r['name']}: failed validations on {failed}")


if __name__ == "__main__":
    main()
