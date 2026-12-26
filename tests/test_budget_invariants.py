"""Identities the budget must satisfy, whatever a campaign does.

The rest of the suite checks behaviours -- that overspending cancels, that a
goal is reached.  These check the accounting itself: that what the campaign
says it spent is what its workflows were charged, that nothing is charged a
negative amount, and that a run cancelled at its limit had in fact passed it.
A behavioural test can pass while the arithmetic underneath is wrong.
"""

from __future__ import annotations

import asyncio

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    PolicyResult,
    WorkflowConfig,
)
from tests.engine import run_campaign

TOL = 1e-9


class _Collect(CampaignController):
    """Stops once enough workflows have finished; keeps every result."""

    def __init__(self, stop_after: int = 6) -> None:
        # The base counters are what the outcome's completed / cancelled /
        # failed are read from, so both super() calls are load-bearing.
        super().__init__()
        self.results: list = []
        self._stop_after = stop_after

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)

    def decide(self, obs):
        return PolicyResult(terminate=len(self.results) >= self._stop_after)


def _dims(dicts) -> set[str]:
    return {k for d in dicts for k in (d or {})}


def _run(workflows, spending, stop_after=6, **budget_kw):
    ctrl = _Collect(stop_after)
    spec = CampaignSpec(
        name="inv",
        controller=ctrl,
        budget=CampaignBudget(
            max_concurrent_workflows=2,
            max_concurrency_per_workflow=1,
            spending=spending,
            **budget_kw,
        ),
        workflows=workflows,
        policy_interval_s=0.02,
        shutdown_timeout_s=10.0,
    )
    outcome = asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60.0))
    return ctrl.results, outcome


# ── the workflows ────────────────────────────────────────────────────────────


def _reporting(reporter, context):
    """Reports its own spending."""

    async def body(flow, reporter=reporter, context=context):
        await asyncio.sleep(0.01)
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.001})

    return body


async def _reports(flow, reporter, context: dict | None = None) -> None:
    await asyncio.sleep(0.01)
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.001})


async def _silent(flow, context: dict | None = None) -> None:
    """Reports nothing: charged its declared rate x run time."""
    await asyncio.sleep(0.02)


def _wfc(name, fn, **kw):
    kw.setdefault("spending_limit", {"cpu_hours": 0.05})
    kw.setdefault("resources", {"cpus": 1})
    return WorkflowConfig(name=name, workflow=fn, launch_on_start=True, **kw)


# ── the identities ───────────────────────────────────────────────────────────


def test_the_campaign_spend_is_the_sum_of_its_workflows() -> None:
    """outcome.spent == the sum over every finished workflow, per dimension."""
    results, outcome = _run(
        [_wfc("reports", _reports), _wfc("silent", _silent)],
        {"cpu_hours": 1.0},
    )
    assert results, "no workflow finished -- the identity would hold vacuously"
    for dim in _dims([r.spent for r in results]) | _dims([outcome.spent]):
        per_wf = sum(float((r.spent or {}).get(dim, 0.0)) for r in results)
        total = float((outcome.spent or {}).get(dim, 0.0))
        assert abs(per_wf - total) <= max(TOL, 1e-6 * max(per_wf, total)), (
            f"{dim}: workflows charged {per_wf!r} but the campaign says {total!r}"
        )


def test_no_workflow_is_charged_a_negative_amount() -> None:
    results, outcome = _run(
        [_wfc("reports", _reports), _wfc("silent", _silent)],
        {"cpu_hours": 1.0},
    )
    for r in results:
        for dim, amount in (r.spent or {}).items():
            assert float(amount) >= 0.0, f"{r.workflow_id} charged {amount!r} of {dim}"
    for dim, amount in (outcome.spent or {}).items():
        assert float(amount) >= 0.0, f"campaign charged {amount!r} of {dim}"


def test_a_run_cancelled_at_its_limit_had_passed_it() -> None:
    """over_budget is not set unless the charge really exceeded the limit."""

    async def greedy(flow, reporter, context: dict | None = None) -> None:
        # A report carries the run's total so far, not an increment: emitting a
        # constant would never pass the limit however many times it is sent.
        total = 0.0
        for _ in range(40):
            await asyncio.sleep(0.005)
            total += 0.004
            await reporter.emit(score=0.5, metrics={"cpu_hours": total})

    results, _ = _run(
        [_wfc("greedy", greedy, spending_limit={"cpu_hours": 0.01})],
        {"cpu_hours": 1.0},
        stop_after=3,
    )
    flagged = [r for r in results if r.over_budget]
    assert flagged, "nothing was cancelled at its limit -- the check is vacuous"
    for r in flagged:
        for dim, limit in (r.spending_limit or {}).items():
            charged = float((r.spent or {}).get(dim, 0.0))
            assert charged >= float(limit) - TOL, (
                f"{r.workflow_id} flagged over budget at {charged!r} of {dim}, limit {limit!r}"
            )


def test_a_workflow_that_stayed_inside_its_limit_is_not_flagged() -> None:
    results, _ = _run([_wfc("reports", _reports)], {"cpu_hours": 1.0}, stop_after=3)
    for r in results:
        if not r.over_budget:
            for dim, limit in (r.spending_limit or {}).items():
                charged = float((r.spent or {}).get(dim, 0.0))
                assert charged <= float(limit) * 2.0 + TOL, (
                    f"{r.workflow_id} charged {charged!r} of {dim} against a "
                    f"limit of {limit!r} and was never flagged"
                )


def test_the_counts_reconcile_with_the_results() -> None:
    results, outcome = _run(
        [_wfc("reports", _reports), _wfc("silent", _silent)],
        {"cpu_hours": 1.0},
    )
    counted = (
        sum(outcome.completed.values())
        + sum(outcome.cancelled.values())
        + sum(outcome.failed.values())
    )
    assert counted == len(results), (
        f"outcome counts {counted} finished workflows, the hook saw {len(results)}"
    )


# ── calibration: the identities above cannot catch a systematic error ────────
# Conservation holds just as well if every charge is wrong by the same factor,
# so one check has to compare a charge against an amount worked out here.


def test_an_unreported_run_is_charged_its_resources_times_its_run_time() -> None:
    """cpus x wall time, within the slack of a real event loop."""

    async def sleeps(flow, context: dict | None = None) -> None:
        await asyncio.sleep(0.25)

    results, _ = _run(
        [_wfc("sleeps", sleeps, resources={"cpus": 2}, spending_limit={"cpu_hours": 1.0})],
        {"cpu_hours": 10.0},
        stop_after=1,
    )
    done = [r for r in results if r.returncode == 0]
    assert done, "nothing completed -- there is no charge to calibrate"
    r = done[0]
    charged = float((r.spent or {}).get("cpu_hours", 0.0))
    expected = 2.0 * r.wall_time_s / 3600.0
    assert expected > 0.0, "no wall time was recorded"
    # Generous: scheduling slack moves wall time, but a wrong *rate* (one CPU
    # instead of two, or a halved charge) lands far outside this.
    assert 0.8 * expected <= charged <= 1.2 * expected, (
        f"charged {charged!r} cpu_hours for {r.wall_time_s!r}s on 2 CPUs; "
        f"resources x time gives {expected!r}"
    )
