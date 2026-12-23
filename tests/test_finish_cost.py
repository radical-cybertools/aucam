"""B3 cost model: a run the controller ended early is not a cost sample.

A run stopped by FINISH ends before it would have on its own, so
its spending is not evidence of what a run of that type costs.  It carries
returncode 0 (it counts as a completion), which is why it has to be excluded
explicitly rather than by the returncode check alone.
"""

from __future__ import annotations

import asyncio

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignDecision,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowReporter,
)
from tests.engine import run_campaign

CAPACITY = {"cpus": 64, "gpus": 8}


class FinishTruncated(CampaignController):
    """Launches one run of each type and sends FINISH to the `truncated` one."""

    def __init__(self) -> None:
        super().__init__()
        self._sent = False
        self.results: list = []
        self.learned: dict = {}
        self._after = 0

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)

    def decide(self, obs: dict) -> PolicyResult:
        # learned_cost is the public view of the B3 cost model.
        for wt, cost in (obs.get("learned_cost") or {}).items():
            self.learned[wt] = cost
        if len(self.results) >= 2:
            self._after += 1
        reqs = []
        if not self._sent:
            self._sent = True
            reqs = [LaunchRequest.make("truncated"), LaunchRequest.make("natural")]
        decisions, reasons = {}, {}
        wf_types = obs.get("wf_types") or {}
        for wf_id in obs.get("live_reports") or {}:
            if wf_types.get(wf_id) == "truncated":
                decisions[wf_id] = CampaignDecision.FINISH
                reasons[wf_id] = "delivered"
        return PolicyResult(
            launch_requests=reqs,
            decisions=decisions,
            reasons=reasons,
            terminate=self._after >= 4,
        )


def _wf(name: str, steps: int) -> WorkflowConfig:
    async def block(flow, reporter: WorkflowReporter) -> None:
        for i in range(steps):
            await reporter.emit(score=1.0, iteration=i)
            await asyncio.sleep(0.05)

    return WorkflowConfig(
        spending_limit={"cpu_hours": 1000.0},
        name=name,
        workflow=block,
        launch_on_start=False,
        resources={"cpus": 2},
    )


def test_a_finished_run_is_not_a_cost_sample() -> None:
    ctl = FinishTruncated()
    spec = CampaignSpec(
        name="finish-cost",
        budget=CampaignBudget(
            capacity=CAPACITY,
            max_concurrent_workflows=4,
            max_concurrency_per_workflow=2,
        ),
        controller=ctl,
        workflows=[_wf("truncated", 40), _wf("natural", 2)],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
        min_cost_samples=1,
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60.0))

    finished = {r.workflow_type for r in ctl.results if getattr(r, "finished", False)}
    assert "truncated" in finished, "the controller did not FINISH the truncated run"

    assert "natural" in ctl.learned, "a run that ended on its own should be a cost sample"
    assert "truncated" not in ctl.learned, (
        "a run stopped by FINISH was averaged into the type's learned cost; "
        "it was stopped early, so its spend is not what a run of this type costs"
    )
