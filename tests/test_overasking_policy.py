"""A scheduling policy that asks for more than the campaign has left.

`size()` is a documented extension point, and the built-in scheduler caps what
it returns to what remains.  A custom policy is under no such obligation, so
AuCaM checks the allocation against the ledger before launching: a request it
cannot afford stays queued rather than starting and blowing the campaign's
limit.

That check had no coverage.  Nothing in the built-in path can reach it -- the
scheduler's own sizing has already capped the allocation by then -- so only a
policy behaving badly exercises it, which is exactly the case it exists for.
"""

from __future__ import annotations

import asyncio
import logging

from aucam import (
    Allocation,
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    SchedulingPolicy,
    WorkflowConfig,
    WorkflowReporter,
)
from tests.engine import run_campaign


async def work(flow, reporter: WorkflowReporter) -> None:
    await asyncio.sleep(0.03)
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.001})


class OverAsking(SchedulingPolicy):
    """Hands back an allocation far beyond the campaign's remaining budget."""

    def __init__(self, asks: float) -> None:
        super().__init__()
        self.asks = asks

    def size(self, request: LaunchRequest, ctx) -> Allocation:
        return Allocation(spending_limit={"cpu_hours": self.asks})


class Ask(CampaignController):
    rounds = 0

    def decide(self, obs: dict) -> PolicyResult:
        self.rounds += 1
        if self.rounds > 30:
            return PolicyResult(terminate=True)
        if self.rounds == 1:
            return PolicyResult(launch_requests=[LaunchRequest.make("w")])
        return PolicyResult()


def _run(asks: float):
    spec = CampaignSpec(
        name="overask",
        budget=CampaignBudget(
            max_concurrent_workflows=2,
            max_concurrency_per_workflow=2,
            spending={"cpu_hours": 0.1},
        ),
        controller=Ask(),
        workflows=[
            WorkflowConfig(
                name="w",
                workflow=work,
                launch_on_start=False,
                spending_limit={"cpu_hours": 0.01},
                cost_rate={"cpu_hours": 1.0},
            )
        ],
        scheduling_policy=OverAsking(asks),
        policy_interval_s=0.03,
        shutdown_timeout_s=5.0,
        idle_exit_s=0.5,
    )
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=40.0))


def test_an_unaffordable_allocation_keeps_the_request_queued(caplog):
    with caplog.at_level(logging.INFO, logger="aucam.campaign"):
        out = _run(asks=5.0)  # 50x the whole campaign budget
    assert out.completed.get("w", 0) == 0, "it must not launch and overspend"
    assert any(
        "stays queued" in r.getMessage() and "remaining" in r.getMessage() for r in caplog.records
    ), "the ledger check should say why it is waiting"


def test_an_affordable_allocation_from_the_same_policy_launches():
    out = _run(asks=0.02)
    assert out.completed.get("w") == 1
