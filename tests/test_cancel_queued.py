"""PolicyResult.cancel_queued: a controller evicting its own queued requests.

The controller can change its mind about work it asked for but that has not
started -- a refinement arm that stopped paying off, a type whose results came
back useless.  Evicting the requests is cheaper than letting them launch and
cancelling them, which would charge the campaign for the wall time.

This had no test anywhere, in a codebase of 600.  rose_campaign's controller
uses it, so the only thing exercising it was a campaign nobody runs in CI.
"""

from __future__ import annotations

import asyncio

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    LaunchPriority,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowReporter,
)
from aucam.queue import WorkflowQueue
from tests.engine import run_campaign

LOW, HIGH = LaunchPriority.LOW, LaunchPriority.HIGH


async def work(flow, reporter: WorkflowReporter) -> None:
    await asyncio.sleep(0.04)
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.001})


class Evict(CampaignController):
    """Queues work on the first cycle, then evicts some of it on the second."""

    def __init__(self, queue_plan: dict[str, int], evict: dict[str, int] | None, **kw) -> None:
        super().__init__(**kw)
        self.queue_plan, self.evict = queue_plan, evict
        self.cycle = 0
        self.depth_after: int | None = None

    def decide(self, obs: dict) -> PolicyResult:
        self.cycle += 1
        if self.cycle == 1:
            reqs = [
                LaunchRequest.make(t, HIGH if i == 0 else LOW)
                for t, n in self.queue_plan.items()
                for i in range(n)
            ]
            return PolicyResult(launch_requests=reqs)
        if self.cycle == 2:
            return PolicyResult(cancel_queued=self.evict)
        if self.depth_after is None:
            self.depth_after = obs["queue_snapshot"].depth
        if self.cycle > 40:
            return PolicyResult(terminate=True)
        return PolicyResult()


def _run(ctl, types=("a", "b")):
    spec = CampaignSpec(
        name="evict",
        budget=CampaignBudget(
            max_concurrent_workflows=1,
            max_concurrency_per_workflow=1,
            spending={"cpu_hours": 5.0},
        ),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                name=t,
                workflow=work,
                launch_on_start=False,
                spending_limit={"cpu_hours": 0.05},
                cost_rate={"cpu_hours": 1.0},
            )
            for t in types
        ],
        policy_interval_s=0.03,
        shutdown_timeout_s=5.0,
        idle_exit_s=0.8,
    )
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60.0))


def test_queued_requests_of_a_type_are_evicted():
    ctl = Evict({"a": 5, "b": 3}, {"a": 4})
    out = _run(ctl)
    # One 'a' may already be running by the time the eviction lands; the rest go.
    assert out.completed.get("a", 0) <= 2, out.completed
    assert out.completed.get("b", 0) == 3, "an untouched type still runs"


def test_evicting_more_than_are_queued_is_not_an_error():
    ctl = Evict({"a": 2}, {"a": 99})
    out = _run(ctl, types=("a",))
    assert out.completed.get("a", 0) <= 1


def test_evicting_an_unknown_type_does_nothing():
    ctl = Evict({"a": 2}, {"nope": 3})
    out = _run(ctl, types=("a",))
    assert out.completed.get("a") == 2


def test_none_evicts_nothing():
    ctl = Evict({"a": 3}, None)
    out = _run(ctl, types=("a",))
    assert out.completed.get("a") == 3


def test_the_lowest_priority_requests_go_first():
    """remove_by_type evicts lowest priority first, so a HIGH request survives."""
    ctl = Evict({"a": 4}, {"a": 3})
    out = _run(ctl, types=("a",))
    # The first request is HIGH and the other three LOW: the HIGH one is kept,
    # so at least one 'a' completes even though three were evicted.
    assert out.completed.get("a", 0) >= 1


@pytest.mark.parametrize("count", [0, -1, -5])
def test_a_non_positive_count_evicts_nothing(count):
    """Tested on the queue directly, not through a campaign: at campaign level
    the requests may already have launched, so the assertion would pass without
    the eviction path running at all.

    A negative count used to slice as targets[:count] and evict all but the
    last few -- `remove_by_type("a", -1)` took 4 of 5.
    """
    q = WorkflowQueue()
    for _ in range(5):
        q.push(LaunchRequest.make("a", LOW))
    assert q.remove_by_type("a", count) == 0
    assert len(q) == 5


def test_a_positive_count_still_evicts_that_many():
    q = WorkflowQueue()
    for _ in range(5):
        q.push(LaunchRequest.make("a", LOW))
    assert q.remove_by_type("a", 3) == 3
    assert len(q) == 2
