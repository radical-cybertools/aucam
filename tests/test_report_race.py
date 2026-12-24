"""A workflow that finishes while the policy cycle awaits its report.

A remote DataBackend (Redis, Dragon) reads reports in a thread, so the
policy cycle yields in get_report(); a workflow can finish in that time.
That must not end the campaign.
"""

from __future__ import annotations

import asyncio

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    LaunchRequest,
    LocalDictBackend,
    PolicyResult,
    WorkflowConfig,
)
from tests.engine import run_campaign

FINISHED: set[str] = set()


class SlowReadBackend(LocalDictBackend):
    """Returns a report only after its workflow has finished, as a slow remote read can."""

    async def get_report(self, wf_id: str):
        report = await super().get_report(wf_id)
        for _ in range(200):  # up to 10 s
            if wf_id in FINISHED:
                break
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.1)  # let AuCaM handle the finished workflow first
        return report


async def quick(flow, reporter) -> None:
    await reporter.emit(score=1.0)
    await asyncio.sleep(0.05)
    FINISHED.add(reporter.wf_id)


class Runner(CampaignController):
    def __init__(self) -> None:
        super().__init__()
        self.cycles = 0

    def decide(self, obs) -> PolicyResult:
        self.cycles += 1
        if self.cycles == 1:
            return PolicyResult(launch_requests=[LaunchRequest.make("quick") for _ in range(3)])
        return PolicyResult(terminate=self.completed.get("quick", 0) >= 3)


def test_workflow_finishing_during_get_report_does_not_end_campaign() -> None:
    spec = CampaignSpec(
        name="race",
        budget=CampaignBudget(
            capacity={"cpus": 8}, max_concurrent_workflows=3, max_concurrency_per_workflow=3
        ),
        controller=Runner(),
        workflows=[
            WorkflowConfig(
                name="quick",
                workflow=quick,
                launch_on_start=False,
                spending_limit={"cpu_hours": 1.0},
                resources={"cpus": 1},
            )
        ],
        data_backend=SlowReadBackend(),
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )
    outcome = asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60.0))
    assert outcome.exit_reason == "controller_terminate"
    assert outcome.completed == {"quick": 3}
