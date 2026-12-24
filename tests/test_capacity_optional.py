"""A campaign may run with no capacity ceiling at all.

The engine's backend places tasks and decides what its nodes can hold, so
AuCaM counting CPUs on top of it is a second, coarser gate built from a
declaration.  `capacity` is now a ceiling a campaign may keep itself to -- for
sharing an allocation, or deliberately holding back -- and not a description of
the machine.  Without it, what AuCaM has in flight is bounded by the
concurrency caps.
"""

from __future__ import annotations

import asyncio

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowReporter,
)
from tests.engine import run_campaign


async def work(flow, reporter: WorkflowReporter, context: dict) -> None:
    await asyncio.sleep(0.05)
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.0002})


class Fill(CampaignController):
    def __init__(self, n: int, **kw) -> None:
        super().__init__(**kw)
        self.n, self.sent = n, False
        self.peak_running = 0

    def decide(self, obs: dict) -> PolicyResult:
        self.peak_running = max(self.peak_running, sum(obs.get("running", {}).values()))
        if self.is_goal_reached():
            return PolicyResult(terminate=True)
        reqs = [] if self.sent else [LaunchRequest.make("w") for _ in range(self.n)]
        self.sent = True
        return PolicyResult(launch_requests=reqs)


def _run(ctl, *, capacity=None, resources=None, max_concurrent=4):
    budget = dict(
        max_concurrent_workflows=max_concurrent,
        max_concurrency_per_workflow=max_concurrent,
        spending={"cpu_hours": 5.0},
    )
    if capacity is not None:
        budget["capacity"] = capacity
    spec = CampaignSpec(
        name="nocap",
        budget=CampaignBudget(**budget),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                name="w",
                workflow=work,
                launch_on_start=False,
                spending_limit={"cpu_hours": 0.05},
                **({"resources": resources} if resources else {}),
            )
        ],
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
        idle_exit_s=1.0,
    )
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60.0))


def test_capacity_is_no_longer_required():
    """It used to raise; a campaign may now leave the ceiling unset."""
    CampaignBudget(max_concurrent_workflows=1, max_concurrency_per_workflow=1)


def test_a_bad_capacity_is_still_rejected():
    for bad in ({"nodes": 2}, {"cpus": -1}):
        with pytest.raises(ValueError):
            CampaignBudget(max_concurrent_workflows=1, max_concurrency_per_workflow=1, capacity=bad)


def test_without_a_ceiling_resources_do_not_hold_work_back():
    """Six runs of 8 CPUs each, no ceiling: all of them run, bounded only by
    max_concurrent_workflows.  With a ceiling of 8 they would go one at a time."""
    ctl = Fill(6, goal_type="w", goal_n=6)
    out = _run(ctl, resources={"cpus": 8}, max_concurrent=4)
    assert out.completed.get("w") == 6
    assert ctl.peak_running > 1, "the concurrency cap should bound this, not the resources"


def test_a_ceiling_still_holds_work_back_when_set():
    """The mechanism is unchanged for a campaign that opts into it."""
    ctl = Fill(4, goal_type="w", goal_n=4)
    out = _run(ctl, capacity={"cpus": 8}, resources={"cpus": 8}, max_concurrent=4)
    assert out.completed.get("w") == 4
    assert ctl.peak_running == 1, "8 of 8 CPUs each: one at a time"


def test_without_a_ceiling_the_observation_has_no_capacity():
    seen: list[dict] = []

    class Watch(Fill):
        def decide(self, obs: dict) -> PolicyResult:
            seen.append(dict(obs["budget"].get("capacity") or {}))
            return super().decide(obs)

    _run(Watch(2, goal_type="w", goal_n=2), resources={"cpus": 8})
    assert seen and all(s == {} for s in seen)
