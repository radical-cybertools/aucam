"""
Reporter integration test for AuCaM.

Two campaigns, each tested alone and then one after the other on one manager:

  scalar  — good_worker emits score=0.9 (float); bad_worker emits score=0.1.
            Controller cancels workers with score < THRESHOLD.

  dict    — sim_worker emits score={"loss": 0.05, "converged": True} (dict).
            Controller reads score["loss"] and score["converged"] to decide.
            A diverging_worker emits score={"loss": 99.0, "converged": False}
            and is cancelled.

Assertions:
  - Scalar campaign: ≥ GOAL_COMPLETIONS good completions; ≥ 1 bad cancellation.
  - Dict campaign: ≥ 1 sim_worker completion; ≥ 1 diverging_worker cancellation.
"""

import asyncio

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignDecision,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowReport,
    WorkflowReporter,
    WorkflowResult,
)
from tests.engine import run_campaign

CAPACITY = {"cpus": 1024, "gpus": 64}  # the allocation tests run on


THRESHOLD = 0.5
GOAL_COMPLETIONS = 2
LOSS_THRESHOLD = 1.0  # cancel if loss > this


# ── Workflow coroutines ───────────────────────────────────────────────────────

# -- scalar-score workers --


async def good_worker(flow, reporter: WorkflowReporter) -> None:
    for i in range(5):
        await asyncio.sleep(0.05)
        await reporter.emit(score=0.9, metrics={"iter": i})


async def bad_worker(flow, reporter: WorkflowReporter) -> None:
    i = 0
    while True:  # runs until cancelled
        await asyncio.sleep(0.05)
        await reporter.emit(score=0.1, metrics={"iter": i})
        i += 1


# -- dict-score workers --


async def sim_worker(flow, reporter: WorkflowReporter) -> None:
    """Converging simulation — emits a dict score."""
    for i in range(5):
        await asyncio.sleep(0.05)
        await reporter.emit(
            score={"loss": max(0.01, 0.5 - i * 0.1), "converged": i >= 4},
            metrics={"iter": i},
        )


async def diverging_worker(flow, reporter: WorkflowReporter) -> None:
    """Diverging simulation — should be cancelled."""
    i = 0
    while True:
        await asyncio.sleep(0.05)
        await reporter.emit(
            score={"loss": 99.0 + i, "converged": False},
            metrics={"iter": i},
        )
        i += 1


# ── Controllers ───────────────────────────────────────────────────────────────


class ScoreController(CampaignController):
    """Scalar-score controller: cancel if score (float) < THRESHOLD."""

    def __init__(self) -> None:
        self.completions: int = 0
        self.cancelled: list[str] = []
        self._bad_launched: bool = False

    def decide(self, obs: dict) -> PolicyResult:
        running = obs.get("running", {})
        live: dict[str, WorkflowReport] = obs.get("live_reports", {})
        q = obs["queue_snapshot"]

        decisions: dict[str, CampaignDecision] = {}
        for wf_id, report in live.items():
            if isinstance(report.score, float) and report.score < THRESHOLD:
                decisions[wf_id] = CampaignDecision.CANCEL
                if wf_id not in self.cancelled:
                    self.cancelled.append(wf_id)

        requests: list[LaunchRequest] = []

        good_inflight = (
            self.completions + running.get("good_worker", 0) + q.by_type.get("good_worker", 0)
        )
        if good_inflight < GOAL_COMPLETIONS:
            requests.append(LaunchRequest.make("good_worker", requester="score-ctrl"))

        bad_inflight = running.get("bad_worker", 0) + q.by_type.get("bad_worker", 0)
        if bad_inflight == 0 and not decisions and not self._bad_launched:
            requests.append(LaunchRequest.make("bad_worker", requester="score-ctrl"))
            self._bad_launched = True

        terminate = self.completions >= GOAL_COMPLETIONS and not running and q.total_queued == 0
        return PolicyResult(terminate=terminate, decisions=decisions, launch_requests=requests)


class DictScoreController(CampaignController):
    """Dict-score controller: cancel if score["loss"] > LOSS_THRESHOLD."""

    def __init__(self) -> None:
        self.completions: int = 0
        self.cancelled: list[str] = []
        self._div_launched: bool = False

    def decide(self, obs: dict) -> PolicyResult:
        running = obs.get("running", {})
        live: dict[str, WorkflowReport] = obs.get("live_reports", {})
        q = obs["queue_snapshot"]

        decisions: dict[str, CampaignDecision] = {}
        for wf_id, report in live.items():
            if isinstance(report.score, dict):
                if report.score.get("loss", 0) > LOSS_THRESHOLD:
                    decisions[wf_id] = CampaignDecision.CANCEL
                    if wf_id not in self.cancelled:
                        self.cancelled.append(wf_id)

        requests: list[LaunchRequest] = []

        sim_inflight = (
            self.completions + running.get("sim_worker", 0) + q.by_type.get("sim_worker", 0)
        )
        if sim_inflight < 1:
            requests.append(LaunchRequest.make("sim_worker", requester="dict-ctrl"))

        div_inflight = running.get("diverging_worker", 0) + q.by_type.get("diverging_worker", 0)
        if div_inflight == 0 and not decisions and not self._div_launched:
            requests.append(LaunchRequest.make("diverging_worker", requester="dict-ctrl"))
            self._div_launched = True

        terminate = self.completions >= 1 and not running and q.total_queued == 0
        return PolicyResult(terminate=terminate, decisions=decisions, launch_requests=requests)


# ── Tests ─────────────────────────────────────────────────────────────────────


def test_scalar_score_cancellation() -> None:
    """Float score: cancel workers below threshold, complete the rest."""
    asyncio.run(_run_scalar())


def test_dict_score_cancellation() -> None:
    """Dict score: cancel workers whose score['loss'] exceeds threshold."""
    asyncio.run(_run_dict())


def test_both_campaigns_in_sequence() -> None:
    """Scalar and dict campaigns run one after the other on the same CampaignManager."""
    asyncio.run(_run_both())


async def _run_scalar() -> None:
    ctrl = ScoreController()

    def good_hook(r: WorkflowResult) -> None:
        if r.returncode == 0:
            ctrl.completions += 1

    spec = CampaignSpec(
        name="scalar",
        budget=CampaignBudget(
            capacity=CAPACITY, max_concurrent_workflows=3, max_concurrency_per_workflow=3
        ),
        controller=ctrl,
        workflows=[
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="good_worker",
                workflow=good_worker,
                launch_on_start=False,
                on_completion=good_hook,
            ),
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="bad_worker",
                workflow=bad_worker,
                launch_on_start=False,
            ),
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )

    await asyncio.wait_for(run_campaign(spec), timeout=15.0)

    assert ctrl.completions >= GOAL_COMPLETIONS, (
        f"Expected {GOAL_COMPLETIONS} good completions, got {ctrl.completions}"
    )
    assert len(ctrl.cancelled) >= 1, "Expected ≥1 bad_worker cancellation"


async def _run_dict() -> None:
    ctrl = DictScoreController()

    def sim_hook(r: WorkflowResult) -> None:
        if r.returncode == 0:
            ctrl.completions += 1

    spec = CampaignSpec(
        name="dict",
        budget=CampaignBudget(
            capacity=CAPACITY, max_concurrent_workflows=3, max_concurrency_per_workflow=3
        ),
        controller=ctrl,
        workflows=[
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="sim_worker",
                workflow=sim_worker,
                launch_on_start=False,
                on_completion=sim_hook,
            ),
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="diverging_worker",
                workflow=diverging_worker,
                launch_on_start=False,
            ),
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )

    await asyncio.wait_for(run_campaign(spec), timeout=15.0)

    assert ctrl.completions >= 1, "Expected ≥1 sim_worker completion"
    assert len(ctrl.cancelled) >= 1, "Expected ≥1 diverging_worker cancellation"


async def _run_both() -> None:
    scalar_ctrl = ScoreController()
    dict_ctrl = DictScoreController()

    def good_hook(r: WorkflowResult) -> None:
        if r.returncode == 0:
            scalar_ctrl.completions += 1

    def sim_hook(r: WorkflowResult) -> None:
        if r.returncode == 0:
            dict_ctrl.completions += 1

    scalar_spec = CampaignSpec(
        name="scalar",
        budget=CampaignBudget(
            capacity=CAPACITY, max_concurrent_workflows=3, max_concurrency_per_workflow=3
        ),
        controller=scalar_ctrl,
        workflows=[
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="good_worker",
                workflow=good_worker,
                launch_on_start=False,
                on_completion=good_hook,
            ),
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="bad_worker",
                workflow=bad_worker,
                launch_on_start=False,
            ),
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )
    dict_spec = CampaignSpec(
        name="dict",
        budget=CampaignBudget(
            capacity=CAPACITY, max_concurrent_workflows=3, max_concurrency_per_workflow=3
        ),
        controller=dict_ctrl,
        workflows=[
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="sim_worker",
                workflow=sim_worker,
                launch_on_start=False,
                on_completion=sim_hook,
            ),
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="diverging_worker",
                workflow=diverging_worker,
                launch_on_start=False,
            ),
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )

    # One manager runs the two campaigns one after the other.
    await asyncio.wait_for(run_campaign(scalar_spec), timeout=15.0)
    await asyncio.wait_for(run_campaign(dict_spec), timeout=15.0)

    assert scalar_ctrl.completions >= GOAL_COMPLETIONS
    assert len(scalar_ctrl.cancelled) >= 1
    assert dict_ctrl.completions >= 1
    assert len(dict_ctrl.cancelled) >= 1
