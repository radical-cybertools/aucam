"""The program that cmd_sim_worker runs in the demo campaign.

Run as an executable task by the cmd_sim_worker block in workflows.py.
Reads CM_WORKFLOW_ID / CM_DATA_ENDPOINT / CM_DATA_BACKEND from the environment,
and its spending limit from CM_SPENDING_LIMIT_CPU_HOURS (set by AuCaM),
runs a synthetic simulation identical to the in-process sim_worker, and emits
scores via the language-neutral client (aucam_client); a non-Python
program would call the `aucam-report` command instead.

Exit 0 = success, non-zero = failure.
"""

from __future__ import annotations

# Locate the aucam repo root so aucam_client is importable.
import os
import random
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
# campaigns/hpc_campaign → aucam/src, where the packages live
_root = os.path.join(_here, "..", "..", "src")
sys.path.insert(0, os.path.abspath(_root))

from aucam_client import Reporter  # noqa: E402


def main() -> int:
    reporter = Reporter()

    n_iters = int(os.environ.get("DEMO_N_ITERS", "10"))
    sleep_s = float(os.environ.get("DEMO_SLEEP_S", "0.08"))
    # This run's spending limit from AuCaM; spending = its CPUs × wall time.
    limit = float(os.environ.get("CM_SPENDING_LIMIT_CPU_HOURS", "inf"))
    respect = os.environ.get("DEMO_RESPECT_LIMIT", "1") == "1"
    # The CPUs it is built to use, but no more than AuCaM gave it
    # (CM_RESOURCES_CPUS); twice what it is built for to overuse them.
    need = float(os.environ.get("DEMO_CPUS", "1"))
    cpus = min(need, float(os.environ.get("CM_RESOURCES_CPUS", need)))
    if os.environ.get("DEMO_RESPECT_RESOURCES", "1") != "1":
        cpus = 2 * need
    t0 = time.monotonic()

    def spent() -> float:
        return cpus * (time.monotonic() - t0) / 3600.0

    converge = random.random() < 0.65  # 65% convergence rate (same as sim_worker)

    score = 0.5
    for step in range(n_iters):
        # Stay within the spending limit: stop before a step that would pass it.
        # A step costs its wall time x the CPUs held, as spent() charges it and as
        # workflows.py does; without the CPUs it was under-counted by that factor
        # and the worker overshot its limit.
        if respect and spent() + cpus * sleep_s / 3600.0 > limit:
            break
        # Check for a CM signal before each step; CANCEL (with a grace period):
        # stop here, keeping what was reported.
        sig = reporter.poll_signal()
        if sig == "PAUSE":
            sig = reporter.wait_for_resume()
        if sig == "CANCEL":
            break

        # Simulate score drift.
        delta = random.gauss(+0.05, 0.1) if converge else random.gauss(-0.08, 0.1)
        score = max(0.0, min(1.0, score + delta))

        reporter.emit(
            score=score,
            metrics={
                "step": step,
                "converging": converge,
                "cpu_hours": spent(),
                "cpus_in_use": cpus,
            },
            iteration=step,
        )
        time.sleep(sleep_s)

    # Final emit with the terminal score.
    reporter.emit(
        score=score,
        metrics={
            "step": n_iters,
            "converging": converge,
            "score": score,
            "cpu_hours": spent(),
            "cpus_in_use": cpus,
        },
        iteration=n_iters,
    )
    # Last: tell AuCaM it finished (lets a restarted AuCaM adopt this program).
    reporter.done(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
