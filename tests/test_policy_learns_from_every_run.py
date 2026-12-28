"""The scheduling policy learns from every finished workflow, whoever requested it."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from aucam import (
    BanditSchedulingPolicy,
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowDependency,
)
from aucam.checkpoint import (
    ActiveWorkflowRecord,
    CampaignCheckpoint,
    checkpoint_path,
    write_checkpoint,
)

from .engine import run_campaign


async def work(flow, reporter) -> None:
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.01})


def _type(name: str, **kw) -> WorkflowConfig:
    return WorkflowConfig(
        name=name, workflow=work, spending_limit={"cpu_hours": 0.02}, resources={"cpus": 1}, **kw
    )


def _run(controller, workflows, policy, **kw):
    spec = CampaignSpec(
        name="learn",
        budget=CampaignBudget(2, 2, spending={"cpu_hours": 10.0}),
        controller=controller,
        workflows=workflows,
        scheduling_policy=policy,
        policy_interval_s=0.05,
        idle_exit_s=0.3,
        shutdown_timeout_s=5.0,
        **kw,
    )
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60))


def _learned(policy: BanditSchedulingPolicy) -> dict[str, int]:
    return {name: stats["n"] for name, stats in policy.arm_stats().items()}


def test_runs_at_the_start_and_from_a_dependency_count() -> None:
    policy = BanditSchedulingPolicy()
    outcome = _run(
        CampaignController(),
        [_type("sim"), _type("analysis", launch_on_start=False)],
        policy,
        dependencies=[WorkflowDependency("sim", "analysis")],
    )
    assert outcome.completed == {"sim": 1, "analysis": 1}
    assert _learned(policy) == {"sim": 1, "analysis": 1}


def test_a_run_repeated_after_a_restart_counts(tmp_path: Path) -> None:
    write_checkpoint(
        checkpoint_path(str(tmp_path), "learn"),
        CampaignCheckpoint(
            campaign_name="learn",
            active=[ActiveWorkflowRecord("learn.sim.dead", "sim", started_at=time.time() - 1)],
        ),
    )
    policy = BanditSchedulingPolicy()
    outcome = _run(CampaignController(), [_type("sim")], policy, checkpoint_dir=str(tmp_path))
    assert outcome.completed == {"sim": 1}
    assert _learned(policy) == {"sim": 1}


@pytest.mark.parametrize("requester", ["policy_agent", "my-controller"])
def test_the_requester_makes_no_difference(requester: str) -> None:
    class Once(CampaignController):
        sent = False

        def decide(self, obs: dict) -> PolicyResult:
            if self.sent:
                return PolicyResult()
            self.sent = True
            return PolicyResult(launch_requests=[LaunchRequest.make("sim", requester=requester)])

    policy = BanditSchedulingPolicy()
    _run(Once(), [_type("sim", launch_on_start=False)], policy)
    assert _learned(policy) == {"sim": 1}
