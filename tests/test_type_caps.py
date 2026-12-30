"""W1 — a concurrency cap per workflow type (WorkflowConfig.max_running)."""

from __future__ import annotations

import asyncio

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    FIFOSchedulingPolicy,
    LaunchPriority,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowReporter,
)
from tests.engine import run_campaign


async def work(flow, reporter: WorkflowReporter) -> None:
    await asyncio.sleep(0.1)
    await reporter.emit(score=1.0)


class Fill(CampaignController):
    def __init__(self, priority=LaunchPriority.NORMAL) -> None:
        super().__init__()
        self.priority = priority
        self.sent = False
        self.peak: dict[str, int] = {}
        self.done = 0

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.done += 1

    def decide(self, obs: dict) -> PolicyResult:
        for t, n in obs["running"].items():
            self.peak[t] = max(self.peak.get(t, 0), n)
        reqs = []
        if not self.sent:
            self.sent = True
            reqs = [LaunchRequest.make(t, priority=self.priority) for t in ["big", "small"] * 5]
        return PolicyResult(launch_requests=reqs, terminate=self.done >= 10)


@pytest.mark.parametrize("policy", [None, "fifo"])
@pytest.mark.parametrize("priority", [LaunchPriority.NORMAL, LaunchPriority.CRITICAL])
def test_each_type_keeps_its_own_cap(policy, priority):
    ctl = Fill(priority)
    spec = CampaignSpec(
        name="caps",
        budget=CampaignBudget(max_concurrent_workflows=5, max_concurrency_per_workflow=3),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="big",
                workflow=work,
                launch_on_start=False,
                learn=False,
                max_running=1,
            ),
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="small",
                workflow=work,
                launch_on_start=False,
                learn=False,
            ),
        ],
        scheduling_policy=FIFOSchedulingPolicy() if policy == "fifo" else None,
        policy_interval_s=0.01,
        shutdown_timeout_s=5.0,
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))
    assert ctl.peak["big"] == 1
    assert ctl.peak["small"] == 3


class Rewrites(FIFOSchedulingPolicy):
    """Asks for everything, and changes the caps it is shown to ``cap``."""

    def __init__(self, cap: int) -> None:
        self.cap = cap

    def select(self, candidates, ctx):
        for t in ("big", "small"):
            ctx.max_running_by_type[t] = self.cap
        return list(candidates)


@pytest.mark.parametrize("cap", [0, 99])
def test_a_policy_cannot_change_the_caps(cap):
    running = {"big": 0, "small": 0}
    peak = dict(running)

    def counted(name: str):
        async def run(flow, reporter: WorkflowReporter) -> None:
            running[name] += 1
            peak[name] = max(peak[name], running[name])
            await asyncio.sleep(0.05)
            await reporter.emit(score=1.0)
            running[name] -= 1

        return run

    def _type(name: str, **kw) -> WorkflowConfig:
        return WorkflowConfig(
            spending_limit={"cpu_hours": 1000.0},
            resources={"cpus": 1},
            name=name,
            workflow=counted(name),
            launch_on_start=False,
            # The huge limit means "no limit", and these runs are charged by the
            # time they take.  Learning would replace it with the measured cost
            # plus 25%, and cancel any run that a loaded machine made slower
            # than that -- which is nothing to do with the caps under test.
            learn=False,
            **kw,
        )

    ctl = Fill()
    spec = CampaignSpec(
        name="caps",
        budget=CampaignBudget(max_concurrent_workflows=5, max_concurrency_per_workflow=3),
        controller=ctl,
        workflows=[_type("big", max_running=1), _type("small")],
        scheduling_policy=Rewrites(cap),
        policy_interval_s=0.01,
        shutdown_timeout_s=5.0,
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))
    assert ctl.completed == {"big": 5, "small": 5}
    assert peak == {"big": 1, "small": 3}


def test_max_running_validation():
    with pytest.raises(ValueError):
        WorkflowConfig(
            spending_limit={"cpu_hours": 1000.0},
            resources={"cpus": 1},
            name="x",
            workflow=work,
            max_running=0,
        )
