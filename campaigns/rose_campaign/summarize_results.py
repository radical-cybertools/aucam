"""Print the numbers the README quotes, from results/*.json.

    python summarize_results.py

Per arm: targets delivered with a validated surrogate, cpu-hours, simulations
and wall time (mean ± sd over repeats), and for the AuCaM campaign what it
did: learners cancelled and why, validations failed and recovered, learners
continued from another's data.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter

from plot_results import ARMS, RESULTS, cpu_hours, delivered, simulations, wall_minutes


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
        f"{'arm':10}{'n':>3}  {'delivered (of 3)':18}{'cpu-hours':20}{'simulations':18}{'minutes':14}"
    )
    for name, rs in runs.items():
        if not rs:
            continue
        print(
            f"{name:10}{len(rs):>3}  "
            f"{ms([delivered(r) for r in rs], '{:.2f}'):18}"
            f"{ms([cpu_hours(r) for r in rs], '{:.3f}'):20}"
            f"{ms([simulations(r) for r in rs], '{:.0f}'):18}"
            f"{ms([wall_minutes(r) for r in rs], '{:.2f}'):14}"
        )

    print("\ntargets not delivered, by arm: (repeat, target, validated mse)")
    for name, rs in runs.items():
        missed = [
            (r["name"], t, (r["summary"].get("val_mse") or {}).get(t))
            for r in rs
            for t, ok in (r["summary"].get("delivered") or {}).items()
            if not ok
        ]
        print(f"  {name:10}{len(missed):>3}  {missed}")

    camp = runs.get("campaign") or []
    if camp:
        cancels, vals, launches = Counter(), Counter(), Counter()
        for r in camp:
            for w in r["workflows"]:
                if w["workflow_type"].startswith("learn_") and w["returncode"] == -1:
                    why = (w["reason"] or "").split(":")[0]
                    cancels[
                        why.split(" ")[0] if "delivered" not in why else "target delivered"
                    ] += 1
            for e in r.get("events", []):
                if e["event"] == "validation":
                    vals["passed" if e["passed"] else "failed"] += 1
                if e["event"] == "launch" and e.get("warm_start"):
                    launches[e["why"]] += 1
        print("\ncampaign, over all repeats:")
        print(f"  learners cancelled: {dict(cancels)}")
        print(f"  validations: {dict(vals)}")
        print(f"  learners continued from another's data: {dict(launches)}")


if __name__ == "__main__":
    main()
