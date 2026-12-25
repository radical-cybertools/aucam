"""budget_floor: the smallest spending limit that makes a launch worth starting.

A type can declare the least budget a run of it needs to do anything useful.
When the scheduler would hand it less, AuCaM drops the request rather than let
the workflow spin up and reject itself from the inside.

These tests exist because that path had no coverage at all, and a stray
`return "unfit"` left behind while removing the capacity check sat inside this
loop -- which silently stopped every type with a budget_floor from ever
launching, while the whole suite stayed green.
"""

from __future__ import annotations

import asyncio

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


async def work(flow, reporter: WorkflowReporter) -> None:
    await asyncio.sleep(0.03)
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.001})


class Ask(CampaignController):
    def __init__(self, n: int, **kw) -> None:
        super().__init__(**kw)
        self.n, self.sent, self.rounds = n, False, 0

    def decide(self, obs: dict) -> PolicyResult:
        self.rounds += 1
        if self.is_goal_reached() or self.rounds > 300:
            return PolicyResult(terminate=True)
        reqs = [] if self.sent else [LaunchRequest.make("w") for _ in range(self.n)]
        self.sent = True
        return PolicyResult(launch_requests=reqs)


def _run(*, floor: dict | None, limit: float, campaign: float, n: int = 2, goal: int | None = None):
    ctl = Ask(n, **({"goal_type": "w", "goal_n": goal} if goal else {}))
    spec = CampaignSpec(
        name="floor",
        budget=CampaignBudget(
            max_concurrent_workflows=2,
            max_concurrency_per_workflow=2,
            spending={"cpu_hours": campaign},
        ),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                name="w",
                workflow=work,
                launch_on_start=False,
                spending_limit={"cpu_hours": limit},
                cost_rate={"cpu_hours": 1.0},
                budget_floor=floor or {},
                learn=False,
            )
        ],
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
        idle_exit_s=0.8,
    )
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60.0))


def test_a_type_that_meets_its_floor_launches_normally():
    """The regression: with the stray return in place this completed nothing."""
    out = _run(floor={"cpu_hours": 0.01}, limit=0.05, campaign=1.0, n=2, goal=2)
    assert out.completed.get("w") == 2
    assert out.unfit_dropped == 0


def test_a_type_with_no_floor_launches_normally():
    out = _run(floor=None, limit=0.05, campaign=1.0, n=2, goal=2)
    assert out.completed.get("w") == 2


def test_a_request_given_less_than_its_floor_is_dropped():
    """The campaign budget cannot stretch to the floor, so the run never starts."""
    out = _run(floor={"cpu_hours": 0.5}, limit=0.5, campaign=0.2, n=2)
    assert out.completed.get("w", 0) == 0
    assert out.unfit_dropped >= 1


def test_a_floor_in_a_dimension_the_limit_does_not_name_is_dropped():
    out = _run(floor={"gpu_hours": 1.0}, limit=0.05, campaign=1.0, n=1)
    assert out.completed.get("w", 0) == 0
    assert out.unfit_dropped >= 1
