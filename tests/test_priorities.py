"""Every policy follows the controller's priorities, and chooses among equals."""

from __future__ import annotations

import asyncio

import pytest

from aucam import (
    BanditSchedulingPolicy,
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    FIFOSchedulingPolicy,
    LaunchPriority,
    LaunchRequest,
    PolicyResult,
    RankingSchedulingPolicy,
    TelemetrySnapshot,
    WorkflowConfig,
    WorkflowResult,
)
from aucam.scheduler import SchedulingContext
from tests.engine import run_campaign

LOW, NORMAL, HIGH = LaunchPriority.LOW, LaunchPriority.NORMAL, LaunchPriority.HIGH


def _ctx(slots: int, per_type: int = 9, **running: int) -> SchedulingContext:
    return SchedulingContext(
        running_by_type=running,
        max_concurrency=slots + sum(running.values()),
        max_concurrency_per_type=per_type,
        telemetry=TelemetrySnapshot(),
        history=[],
        policy_cycles=1,
        campaign_name="c",
    )


def _trained() -> BanditSchedulingPolicy:
    """A bandit that has seen "good" succeed and "bad" fail."""
    policy = BanditSchedulingPolicy()
    for wf_type, rc in [("good", 0), ("bad", 1)] * 5:
        policy.on_outcome(LaunchRequest.make(wf_type), WorkflowResult("id", wf_type, rc, 1.0))
    return policy


def _picks(policy, ctx, *requests) -> list[tuple[str, str]]:
    chosen = policy.select([LaunchRequest.make(t, p) for t, p in requests], ctx)
    return [(r.workflow_type, r.priority.value) for r in chosen]


def test_priority_comes_before_what_the_bandit_learned() -> None:
    picks = _picks(_trained(), _ctx(3), ("good", LOW), ("good", NORMAL), ("bad", HIGH))
    assert picks == [("bad", "HIGH"), ("good", "NORMAL"), ("good", "LOW")]


def test_priority_comes_before_trying_a_new_type() -> None:
    assert _picks(_trained(), _ctx(1), ("new", LOW), ("bad", NORMAL)) == [("bad", "NORMAL")]


@pytest.mark.parametrize("priority", [LOW, NORMAL, HIGH])
def test_among_equal_priorities_the_bandit_decides(priority) -> None:
    picks = _picks(_trained(), _ctx(1), ("bad", priority), ("good", priority))
    assert [t for t, _ in picks] == ["good"]


def test_a_lower_priority_takes_a_slot_a_higher_one_cannot_use() -> None:
    # "good" is at its limit of one.
    picks = _picks(_trained(), _ctx(1, per_type=1, good=1), ("good", HIGH), ("bad", LOW))
    assert picks == [("bad", "LOW")]


def test_a_ranking_applies_among_equal_priorities() -> None:
    # The base of LLMSchedulingPolicy and ADRSchedulingPolicy.
    policy = RankingSchedulingPolicy()
    policy.set_ranking(["first", "second"], None, cycle=1)
    picks = _picks(
        policy, _ctx(4), ("first", LOW), ("second", NORMAL), ("first", NORMAL), ("other", HIGH)
    )
    assert picks == [("other", "HIGH"), ("first", "NORMAL"), ("second", "NORMAL"), ("first", "LOW")]


class _Once(CampaignController):
    """Queues the given requests in the first cycle."""

    def __init__(self, *requests: LaunchRequest) -> None:
        super().__init__()
        self.requests = list(requests)

    def decide(self, obs: dict) -> PolicyResult:
        requests, self.requests = self.requests, []
        return PolicyResult(launch_requests=requests)


def _order(*requests: LaunchRequest, policy=None, **kw) -> list[str]:
    """The types in the order they start, one at a time."""
    order: list[str] = []

    def body(name: str):
        async def workflow(flow, reporter) -> None:
            order.append(name)
            await reporter.emit(score=1.0)

        return workflow

    spec = CampaignSpec(
        name="order",
        budget=CampaignBudget(
            capacity={"cpus": 1}, max_concurrent_workflows=1, max_concurrency_per_workflow=1
        ),
        controller=_Once(*requests),
        workflows=[
            WorkflowConfig(
                name=name,
                workflow=body(name),
                launch_on_start=False,
                spending_limit={"cpu_hours": 1.0},
                resources={"cpus": 1},
            )
            for name in dict.fromkeys(r.workflow_type for r in requests)
        ],
        scheduling_policy=policy,
        policy_interval_s=0.05,
        idle_exit_s=0.3,
        **kw,
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30))
    return order


def _ranked() -> RankingSchedulingPolicy:
    policy = RankingSchedulingPolicy(max_age_cycles=10**6)
    policy.set_ranking(["analysis", "sim", "urgent"], None, cycle=0)
    return policy


@pytest.mark.parametrize("policy", [BanditSchedulingPolicy, FIFOSchedulingPolicy, _ranked])
def test_a_campaign_runs_in_the_controllers_order(policy) -> None:
    requests = [
        LaunchRequest.make(t, p)
        for t, p in [("analysis", LOW), ("sim", NORMAL), ("urgent", HIGH)] * 3
    ]
    assert _order(*requests, policy=policy()) == ["urgent"] * 3 + ["sim"] * 3 + ["analysis"] * 3


def test_waiting_does_not_bring_forward_what_the_bandit_avoids() -> None:
    old = LaunchRequest.make("bad")
    old.enqueued_at -= 3600  # it has aged to HIGH in the queue
    assert _order(old, LaunchRequest.make("good"), policy=_trained()) == ["good", "bad"]
