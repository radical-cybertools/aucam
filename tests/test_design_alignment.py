"""Behaviour described in the AuCaM design document (doc ↔ code alignment).

1. SIGTERM / SIGINT shuts campaigns down gracefully (final checkpoint, exit reason).
2. The scheduler enforces max_concurrency_per_workflow for every request,
   including CRITICAL ones and whatever a custom policy returns.
3. A restored campaign does not add duplicate initial launch requests.
4. CampaignOutcome.goal_reached is True when the campaign's goals were met.
5. A controller's budget observation is the campaign's ledger.
6. Remote backends: the final report is read when the workflow ends
   (WorkflowResult.final_metrics / final_score).
7. Node telemetry correlation recognises TaskCanceled.
8. run() returns the outcome; one run at a time, and the manager can run again.
9. Removed settings are rejected / gone.
10. A scheduling-policy instance keeps what it learned across runs.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    Goal,
    LaunchPriority,
    LaunchRequest,
    LocalDictBackend,
    PolicyResult,
    SchedulingPolicy,
    WorkflowConfig,
)
from aucam.campaign import _correlate_events
from tests.engine import engine, run_campaign

CAPACITY = {"cpus": 1024, "gpus": 64}  # the allocation tests run on


def _spec(name, controller, workflows, **kw) -> CampaignSpec:
    budget = kw.pop("budget", None) or CampaignBudget(
        capacity=CAPACITY, max_concurrent_workflows=4, max_concurrency_per_workflow=4
    )
    return CampaignSpec(
        name=name,
        budget=budget,
        controller=controller,
        workflows=workflows,
        policy_interval_s=kw.pop("policy_interval_s", 0.05),
        shutdown_timeout_s=5.0,
        **kw,
    )


async def sleeper(flow, reporter) -> None:
    await reporter.emit(score=0.0)
    await asyncio.sleep(30)


# ── 1. graceful shutdown on signal ───────────────────────────────────────────


def test_signal_shuts_campaign_down_gracefully(tmp_path) -> None:
    spec = _spec(
        "sig",
        CampaignController(),
        [
            WorkflowConfig(
                spending_limit={"cpu_hours": 1.0}, resources={"cpus": 1}, name="s", workflow=sleeper
            )
        ],
        checkpoint_dir=str(tmp_path),
    )

    async def main() -> None:
        async with engine() as flow:
            cm = CampaignManager(flow)
            # what the SIGTERM handler does
            asyncio.get_running_loop().call_later(0.5, cm.stop)
            out["o"] = await asyncio.wait_for(cm.run(spec), timeout=20.0)

    out: dict = {}
    asyncio.run(main())
    assert out["o"].exit_reason == "signal"
    ckpt = json.loads((tmp_path / "sig.json").read_text())
    assert ckpt["cancelled"] == 1  # final checkpoint written after cancel
    assert ckpt["active"] == []


# ── 2. per-type cap enforced by the scheduler ────────────────────────────────

running = {"n": 0, "max": 0}


async def counted(flow, reporter) -> None:
    running["n"] += 1
    running["max"] = max(running["max"], running["n"])
    try:
        await asyncio.sleep(0.15)
    finally:
        running["n"] -= 1


class GreedyPolicy(SchedulingPolicy):
    """Ignores the per-type cap."""

    def select(self, candidates, ctx):
        return list(candidates)


class Burst(CampaignController):
    def __init__(self, priority: LaunchPriority) -> None:
        super().__init__(goal_type="c", goal_n=4)
        self._priority = priority
        self._sent = False

    def decide(self, obs):
        reqs = []
        if not self._sent:
            self._sent = True
            reqs = [LaunchRequest.make("c", self._priority) for _ in range(4)]
        return PolicyResult(launch_requests=reqs, terminate=self.is_goal_reached())


@pytest.mark.parametrize("priority", [LaunchPriority.CRITICAL, LaunchPriority.NORMAL])
def test_per_type_cap_enforced(priority) -> None:
    running.update(n=0, max=0)
    spec = _spec(
        "cap",
        Burst(priority),
        [
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="c",
                workflow=counted,
                launch_on_start=False,
            )
        ],
        budget=CampaignBudget(
            capacity=CAPACITY, max_concurrent_workflows=4, max_concurrency_per_workflow=1
        ),
        scheduling_policy=GreedyPolicy(),
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))
    assert running["max"] == 1


# ── 3. no duplicate initial requests after restore ───────────────────────────


async def quick(flow, reporter) -> None:
    await asyncio.sleep(0.1)


class StopWhenIdle(CampaignController):
    def decide(self, obs):
        idle = not obs["running"] and obs["queue_snapshot"].total_queued == 0
        return PolicyResult(terminate=idle and sum(self.completed.values()) > 0)


def test_restore_does_not_duplicate_initial_requests(tmp_path) -> None:
    (tmp_path / "rst.json").write_text(
        json.dumps(
            {
                "campaign_name": "rst",
                "queue": [
                    {
                        "workflow_type": "q",
                        "priority": "NORMAL",
                        "enqueued_at": 0.0,
                        "context": {},
                        "requester": "cm:init",
                    }
                ],
                "active": [],
            }
        )
    )
    ctl = StopWhenIdle()
    spec = _spec(
        "rst",
        ctl,
        [
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="q",
                workflow=quick,
            )
        ],
        checkpoint_dir=str(tmp_path),
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))
    assert ctl.completed == {"q": 1}


# ── 4. goal_reached for Goal-based campaigns ────────────────────────────────


class GoalCtl(CampaignController):
    def goals(self):
        return [Goal(name="g", metric="m", threshold=1.0, direction="maximize")]

    def observe(self, queue_snapshot, budget, running=None, **kw):
        obs = super().observe(queue_snapshot, budget, running, **kw)
        obs["m"] = 1.0
        return obs


def test_goal_reached_when_goals_satisfied() -> None:
    spec = _spec(
        "goal",
        GoalCtl(),
        [
            WorkflowConfig(
                spending_limit={"cpu_hours": 1.0}, resources={"cpus": 1}, name="s", workflow=sleeper
            )
        ],
    )
    outcome = asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))
    assert outcome.goal_reached is True
    assert outcome.exit_reason == "goals_satisfied"


# ── 5. budget observation is the campaign's own ledger entry ────────────────


class BudgetSpy(CampaignController):
    def __init__(self) -> None:
        super().__init__()
        self.seen: dict | None = None

    def decide(self, obs):
        self.seen = obs["budget"]
        return PolicyResult(terminate=True)


def test_budget_observation_is_campaign_ledger() -> None:
    spy = BudgetSpy()
    spec = _spec(
        "b",
        spy,
        [
            WorkflowConfig(
                spending_limit={"cpu_hours": 1.0}, resources={"cpus": 1}, name="s", workflow=sleeper
            )
        ],
        budget=CampaignBudget(
            capacity=CAPACITY,
            max_concurrent_workflows=1,
            max_concurrency_per_workflow=1,
            spending={"cpu_hours": 2.0},
        ),
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))
    assert set(spy.seen) == {"limits", "spent", "in_flight", "burn", "by_type", "capacity"}
    assert spy.seen["limits"] == {"cpu_hours": 2.0}


# ── 6. final report read at the end for remote backends ─────────────────────


class RemoteLikeBackend:
    """LocalDictBackend without the synchronous read (like Redis / Dragon)."""

    def __init__(self) -> None:
        self._b = LocalDictBackend()

    def __getattr__(self, name):
        if name == "sync_get_report":
            raise AttributeError(name)
        return getattr(self._b, name)


async def emit_and_exit(flow, reporter) -> None:
    await reporter.emit(score={"energy": -8.5}, metrics={"cpu_hours": 0.01})


class Collect(CampaignController):
    def __init__(self) -> None:
        super().__init__(goal_type="e", goal_n=1)
        self.results: list = []

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)


def test_final_report_read_for_remote_backend() -> None:
    ctl = Collect()
    spec = _spec(
        "fin",
        ctl,
        [
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="e",
                workflow=emit_and_exit,
            )
        ],
        data_backend=RemoteLikeBackend(),
        policy_interval_s=30.0,
    )

    async def main() -> None:
        async with engine() as flow:
            cm = CampaignManager(flow)

            async def stop() -> None:
                while not ctl.results:
                    await asyncio.sleep(0.05)
                cm.stop()

            stopper = asyncio.ensure_future(stop())
            await asyncio.wait_for(cm.run(spec), timeout=20.0)
            await stopper

    asyncio.run(main())
    r = ctl.results[0]
    assert r.final_score == {"energy": -8.5}
    assert r.final_metrics == {"cpu_hours": 0.01}


# ── 7. TaskCanceled ends the correlation window ─────────────────────────────


def test_correlation_recognises_task_canceled() -> None:
    events = [
        {"event_type": "TaskStarted", "event_time": 0.0, "task_id": "w"},
        {"event_type": "ResourceUpdate", "event_time": 1.0, "cpu_percent": 50.0},
        {"event_type": "TaskCanceled", "event_time": 2.0, "task_id": "w"},
        {"event_type": "ResourceUpdate", "event_time": 50.0, "cpu_percent": 100.0},
    ]
    prof, _ = _correlate_events("w", 100.0, events)
    assert prof["end_time"] == 2.0
    assert prof["cpu_percent_avg"] == 50.0


# ── 8. run() returns the outcome; one run at a time; runs again ─────────────


def test_run_returns_outcome_and_runs_again() -> None:
    async def main(flow) -> None:
        cm = CampaignManager(flow)
        spec = _spec(
            "r1",
            CampaignController(),
            [
                WorkflowConfig(
                    spending_limit={"cpu_hours": 1000.0},
                    resources={"cpus": 1},
                    name="s",
                    workflow=sleeper,
                )
            ],
        )
        task = asyncio.ensure_future(cm.run(spec))
        await asyncio.sleep(0.3)
        with pytest.raises(RuntimeError, match="one campaign at a time"):
            await cm.run(spec)
        cm.stop()
        first = await asyncio.wait_for(task, timeout=20.0)
        assert first.campaign_name == "r1" and first.exit_reason == "signal"
        # The same manager runs the next campaign.
        ctl = CampaignController()
        ctl.decide = lambda obs: PolicyResult(terminate=True)
        second = await asyncio.wait_for(
            cm.run(
                _spec(
                    "r2",
                    ctl,
                    [
                        WorkflowConfig(
                            spending_limit={"cpu_hours": 1000.0},
                            resources={"cpus": 1},
                            name="s",
                            workflow=sleeper,
                        )
                    ],
                )
            ),
            timeout=20.0,
        )
        assert second.campaign_name == "r2"
        assert second.exit_reason == "controller_terminate"

    async def on_one_engine() -> None:
        async with engine() as flow:
            await main(flow)

    asyncio.run(on_one_engine())


# ── 9. removed settings ─────────────────────────────────────────────────────


def test_removed_manager_settings() -> None:
    for kw in ("backend", "slurm_account", "qos", "telemetry_interval_s", "global_budget"):
        with pytest.raises(TypeError):
            CampaignManager(MagicMock(), **{kw: "x"})
    wfc = WorkflowConfig(
        spending_limit={"cpu_hours": 1000.0}, resources={"cpus": 1}, name="w", workflow=sleeper
    )
    assert not hasattr(wfc, "metrics_cls") and not hasattr(wfc, "score_directions")


# ── 10. a policy instance keeps what it learned across runs ─────────────────


def test_policy_instance_reused_across_runs() -> None:
    from aucam import BanditSchedulingPolicy

    shared = BanditSchedulingPolicy()

    async def quick(flow, reporter) -> None:
        await reporter.emit(score=1.0)

    pulls = []
    for name in ("p1", "p2"):
        spec = _spec(
            name,
            CampaignController(launch=["q"], goal_type="q", goal_n=2),
            [
                WorkflowConfig(
                    spending_limit={"cpu_hours": 1000.0},
                    resources={"cpus": 1},
                    name="q",
                    workflow=quick,
                )
            ],
            scheduling_policy=shared,
        )
        asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))
        pulls.append(shared.arm_stats()["q"]["n"])
    # The second campaign adds to what the policy learned in the first.
    assert 0 < pulls[0] < pulls[1]


def test_bandit_has_no_scope_option() -> None:
    from aucam import BanditSchedulingPolicy

    with pytest.raises(TypeError):
        BanditSchedulingPolicy(scope="global")
