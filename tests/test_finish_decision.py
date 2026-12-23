"""FINISH: a workflow the controller judged done is a completion, not a cancel.

A controller steering for quality rather than throughput needs to stop a run
for two different reasons: it is good enough (more time would not improve it)
or it is not worth its next cycle.  Both stop the run the same way, but they
mean opposite things to everything downstream -- the campaign's counts, the
bandit's reward, and what a reader sees in the summary.  CANCEL covered only
the second, so a controller that stopped a run *because it had succeeded*
filed a cancellation and taught the scheduler that the type had failed.

`CampaignDecision.FINISH` stops the workflow exactly as CANCEL does and
records it as completed (returncode 0, `WorkflowResult.finished`), with
`PolicyResult.reasons` carrying why.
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
)
from tests.engine import run_campaign


async def _long_running(flow, reporter) -> None:
    """Runs until AuCaM stops it; reports once so the controller can see it."""
    await reporter.emit(score=1.0, iteration=1)
    for _ in range(400):
        await asyncio.sleep(0.05)


class _StopsIt(CampaignController):
    """Launches one workflow, then stops it with `decision` and a reason."""

    def __init__(self, decision: CampaignDecision) -> None:
        super().__init__(launch=[], goal_type="sim", goal_n=1)
        self._decision = decision
        self.results: list = []
        self._launched = False
        self._stopped = False

    def decide(self, obs: dict) -> PolicyResult:
        res = PolicyResult()
        if not self._launched:
            self._launched = True
            res.launch_requests.append(LaunchRequest.make("sim"))
            return res
        running = [wf for wf, wf_type in (obs.get("wf_types") or {}).items() if wf_type == "sim"]
        if running and not self._stopped:
            self._stopped = True
            res.decisions[running[0]] = self._decision
            res.reasons[running[0]] = "its design reached the bar"
        res.terminate = bool(self.results)
        return res

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)


def _run(decision: CampaignDecision):
    ctl = _StopsIt(decision)
    spec = CampaignSpec(
        name=f"stop-{decision.value.lower()}",
        budget=CampaignBudget(
            capacity={"cpus": 8}, max_concurrent_workflows=1, max_concurrency_per_workflow=1
        ),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                name="sim",
                workflow=_long_running,
                resources={"cpus": 1},
                spending_limit={"cpu_hours": 1.0},
                launch_on_start=False,
            )
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )
    outcome = asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60.0))
    return ctl.results[0], outcome


def test_finish_counts_as_a_completion() -> None:
    result, outcome = _run(CampaignDecision.FINISH)
    assert result.returncode == 0
    assert result.finished is True
    assert result.cancel is None
    assert result.reason == "its design reached the bar"
    assert outcome.completed.get("sim") == 1
    assert not outcome.cancelled
    assert outcome.budget_cancels == 0 and outcome.resource_cancels == 0
    assert outcome.finished == {"sim": 1}


def test_the_summary_says_how_many_were_finished_early() -> None:
    """A reader of the summary should see why the cancel count is low."""
    from aucam import format_campaign_summary

    _, outcome = _run(CampaignDecision.FINISH)
    text = format_campaign_summary(outcome)
    assert "completed      : 1  (1 finished early)" in text


def test_cancel_still_counts_as_a_cancellation() -> None:
    """The control: the same campaign, stopped the other way."""
    result, outcome = _run(CampaignDecision.CANCEL)
    assert result.returncode == -1
    assert result.finished is False
    assert result.reason == "its design reached the bar"  # the reason is carried either way
    assert outcome.cancelled.get("sim") == 1
    assert not outcome.completed
