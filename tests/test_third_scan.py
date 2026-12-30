"""Regression tests for the problems found in the third scan of the code."""

from __future__ import annotations

import asyncio
import math
import time
from types import SimpleNamespace

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    CostCancelRule,
    FIFOSchedulingPolicy,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowReport,
    checkpoint_path,
    read_checkpoint,
)
from aucam._campaign_support import _correlate_events
from aucam.budget import BudgetAllocator
from aucam.campaign import _CampaignInstance, _WorkflowInstance

from .engine import engine, run_campaign


def _type(workflow, **kw) -> WorkflowConfig:
    kw = {"spending_limit": {"cpu_hours": 2.0}, "resources": {"cpus": 1}, **kw}
    return WorkflowConfig(name="w", workflow=workflow, **kw)


def _spec(controller, workflow, *, budget: float = 100.0, **kw) -> CampaignSpec:
    kw = {"policy_interval_s": 0.05, "idle_exit_s": 0.3, "shutdown_timeout_s": 3.0, **kw}
    return CampaignSpec(
        name="c",
        budget=CampaignBudget(2, 2, spending={"cpu_hours": budget}),
        controller=controller,
        workflows=[workflow],
        **kw,
    )


def _run(spec):
    return asyncio.run(asyncio.wait_for(run_campaign(spec), 20))


async def cheap(flow, reporter) -> None:
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.5})


# ── budget_floor and a learned cost ──────────────────────────────────────────


class Limits(CampaignController):
    """Keeps the limit each workflow was given."""

    def __init__(self, n: int) -> None:
        super().__init__(launch=["w"], goal_type="w", goal_n=n)
        self.limits: list[float] = []

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.limits.append(result.spending_limit["cpu_hours"])


def test_a_learned_limit_below_the_floor_is_raised_to_it():
    """Learned: 0.5 x 1.25 = 0.625, under the floor of 1.  Every request after
    the third was dropped, and the campaign ended with 98.5 of 100 unspent."""
    ctl = Limits(8)
    out = _run(_spec(ctl, _type(cheap, budget_floor={"cpu_hours": 1.0})))
    assert out.exit_reason == "goals_satisfied"
    assert out.unfit_dropped == 0
    assert ctl.limits[0] == 2.0  # its starting value
    assert ctl.limits[-1] == 1.0  # the floor
    assert min(ctl.limits) >= 1.0


def test_the_floor_does_not_go_past_the_budget():
    """1.5 spent of 2: the floor of 1 does not fit, though the learned 0.625 might."""
    out = _run(_spec(Limits(8), _type(cheap, budget_floor={"cpu_hours": 1.0}), budget=2.2))
    assert out.exit_reason == "spending_limit"
    assert out.spent["cpu_hours"] <= 2.2


def test_a_requested_amount_below_the_floor_is_still_dropped():
    class Small(CampaignController):
        def decide(self, obs):
            n = self.completed.get("w", 0)
            if n < 3:
                asks = [] if obs["running"] or obs["queue_snapshot"].total_queued else [None]
            else:
                asks = [] if self.asked else [{"cpu_hours": 0.7}]
                self.asked = True
            return PolicyResult(
                launch_requests=[LaunchRequest.make("w", spending_limit=a) for a in asks]
            )

        asked = False

    wf = _type(cheap, budget_floor={"cpu_hours": 1.0}, launch_on_start=False)
    out = _run(_spec(Small(), wf))
    assert out.completed == {"w": 3}
    assert out.unfit_dropped == 1


# ── a campaign that ends while a policy cycle runs ───────────────────────────


class SlowDecision(CampaignController):
    """Takes much longer than idle_exit_s to ask for a second workflow."""

    def __init__(self) -> None:
        super().__init__()
        self.cycles = 0  # since the first workflow finished

    async def decide_async(self, obs):
        self.cycles += bool(self.completed)
        # Not in the first: the campaign cannot end before a cycle has seen
        # the workflow that finished.
        if self.cycles != 2:
            return PolicyResult()
        await asyncio.sleep(3.0)  # the scheduler looks every 2 s
        return PolicyResult(launch_requests=[LaunchRequest.make("w")])


def test_a_campaign_is_not_idle_while_the_controller_decides(tmp_path):
    out = _run(_spec(SlowDecision(), _type(cheap), checkpoint_dir=str(tmp_path)))
    assert out.completed == {"w": 2}
    assert out.exit_reason == "campaign_idle"  # and then it ends
    assert read_checkpoint(checkpoint_path(str(tmp_path), "c")).finished


def test_a_controller_that_is_always_deciding_can_still_go_idle():
    class Busy(CampaignController):
        async def decide_async(self, obs):
            await asyncio.sleep(0.5)
            return PolicyResult()

    t0 = time.monotonic()
    out = _run(_spec(Busy(), _type(cheap), policy_interval_s=0.01))
    assert out.exit_reason == "campaign_idle"
    assert time.monotonic() - t0 < 8.0


def test_a_cycle_that_outlives_the_campaign_leaves_the_final_checkpoint(tmp_path):
    class Late(CampaignController):
        cm = None

        async def decide_async(self, obs):
            if self.completed:
                self.cm._start_shutdown("spending_limit")
                await self.cm._shutdown_task  # the final checkpoint is written
                return PolicyResult(launch_requests=[LaunchRequest.make("w")])
            return PolicyResult()

    async def main():
        ctl = Late()
        async with engine() as flow:
            spec = _spec(ctl, _type(cheap), checkpoint_dir=str(tmp_path))
            ctl.cm = _CampaignInstance(spec, BudgetAllocator(), flow)
            await ctl.cm.run()
        await asyncio.get_running_loop().shutdown_default_executor()  # late writes

    asyncio.run(asyncio.wait_for(main(), 20))
    ckpt = read_checkpoint(checkpoint_path(str(tmp_path), "c"))
    assert ckpt.finished
    assert ckpt.queue == []


# ── task-level accounting ────────────────────────────────────────────────────


def _task_level(controller=None) -> tuple[_CampaignInstance, _WorkflowInstance]:
    """A campaign (limit 10) whose workflow has finished one task of 6 cpu-hours."""
    spec = _spec(controller or CampaignController(), _type(cheap), budget=10.0)
    cm = _CampaignInstance(spec, BudgetAllocator(), SimpleNamespace())
    inst = _WorkflowInstance(
        wf_id="c.w.1",
        workflow_type="w",
        future=asyncio.get_running_loop().create_future(),
        started_at=time.time(),
        request=LaunchRequest.make("w"),
        spending_limit={"cpu_hours": 8.0},
        resources={"cpus": 6},
    )
    cm._active[inst.wf_id] = inst
    cm._wf_tags[inst.wf_id] = inst.wf_id
    cm._estimates[inst.wf_id] = {"cpu_hours": 8.0}
    for etype, hours in (("TaskCreated", 0.0), ("TaskCompleted", 1.0)):
        cm._on_task_event(
            SimpleNamespace(
                event_type=etype,
                task_id="task.1",
                duration_seconds=hours * 3600,
                attributes={"asyncflow.workflow_id": inst.wf_id, "resources": {"cpus": 6}},
            )
        )
    assert cm._allocator.spent("c") == {"cpu_hours": 6.0}
    return cm, inst


def test_finished_tasks_count_once_against_the_campaign_limit():
    async def main():
        cm, inst = _task_level()
        assert not cm._campaign_limit_hit(time.time())  # 6 of 10, not 12
        # What it reports beyond its finished tasks still counts.
        inst.last_report = WorkflowReport(wf_id=inst.wf_id, score=None, metrics={"cpu_hours": 10.5})
        assert cm._campaign_limit_hit(time.time())

    asyncio.run(main())


@pytest.mark.parametrize(("reported", "total"), [(None, 6.0), (7.0, 7.0), (2.0, 6.0)])
def test_finished_tasks_count_once_after_a_restart(reported, total):
    async def main():
        cm, inst = _task_level()
        if reported is not None:
            inst.last_report = WorkflowReport(
                wf_id=inst.wf_id, score=None, metrics={"cpu_hours": reported}
            )
        ckpt = cm._build_checkpoint()
        assert cm._allocator.spent("c") == {"cpu_hours": 6.0}  # the ledger is untouched
        again = _CampaignInstance(cm.spec, BudgetAllocator(), SimpleNamespace())
        again._restore_from_checkpoint(ckpt)
        assert again._allocator.spent("c")["cpu_hours"] == pytest.approx(total)

    asyncio.run(main())


# ── a score that is not a finite number ──────────────────────────────────────


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(("direction", "sign"), [("maximize", 1), ("minimize", -1)])
def test_the_cost_rule_ignores_a_score_that_is_not_finite(bad, direction, sign):
    rule = CostCancelRule("w", {"cpu_hours": 1.0}, direction=direction)
    for score, spent in ((bad, 0.1), (0.5, 0.4), (0.6, 0.8), (0.9, 1.2)):
        assert rule.check("a", sign * score, {"cpu_hours": spent}) is None
    # Such a score is no improvement either.
    assert rule.check("a", bad, {"cpu_hours": 2.3}) is not None


def test_one_nan_score_does_not_spoil_the_mean_of_its_type():
    class See(CampaignController):
        runs = 0
        mean = None

        def decide(self, obs):
            self.mean = obs["budget"]["by_type"].get("w", {}).get("mean_score")
            return super().decide(obs)

    ctl = See(launch=["w"], goal_type="w", goal_n=4)

    async def first_is_nan(flow, reporter) -> None:
        ctl.runs += 1
        await reporter.emit(score=math.nan if ctl.runs == 1 else 1.0, metrics={"cpu_hours": 0.1})

    assert _run(_spec(ctl, _type(first_is_nan))).exit_reason == "goals_satisfied"
    assert ctl.mean == 1.0


# ── what a scheduling policy returns ─────────────────────────────────────────


@pytest.mark.parametrize(
    "extra",
    [
        lambda picked: picked,  # each request twice
        lambda picked: [LaunchRequest.make("typo")],  # ended the campaign: KeyError
        lambda picked: [LaunchRequest.make("w")],  # not one it was given
    ],
    ids=["twice", "unknown-type", "not-queued"],
)
def test_a_policy_launches_only_what_was_asked_for_and_once(extra):
    class Odd(FIFOSchedulingPolicy):
        def select(self, candidates, ctx):
            picked = super().select(candidates, ctx)
            return picked + extra(picked)

    out = _run(_spec(CampaignController(), _type(cheap), scheduling_policy=Odd()))
    assert out.exit_reason == "campaign_idle"
    assert out.completed == {"w": 1}  # the one launched at the start


# ── how a workflow stopped at the end is recorded ────────────────────────────


@pytest.mark.parametrize(("exits", "cancel"), [(False, "forced"), (True, "graceful")])
def test_a_workflow_stopped_at_the_shutdown_timeout_is_forced(exits, cancel):
    async def long(flow, reporter) -> None:
        while not (exits and await reporter.poll()):
            await asyncio.sleep(0.02)

    class End(CampaignController):
        how: list = []

        def on_complete(self, result):
            super().on_complete(result)
            self.how = [*self.how, result.cancel]

        def decide(self, obs):
            return PolicyResult(terminate=bool(obs["running"]))

    ctl = End()
    t0 = time.monotonic()
    _run(_spec(ctl, _type(long, cancel_grace_s=30.0), shutdown_timeout_s=0.5))
    assert ctl.how == [cancel]
    assert time.monotonic() - t0 < 5.0


# ── the resource profile of a workflow ───────────────────────────────────────


def _profile(node_id, *samples) -> dict:
    events = [{"event_type": "TaskStarted", "task_id": "a", "event_time": 1.0}]
    events += [
        {"event_type": "ResourceUpdate", "event_time": 2.0, "node_id": n, "cpu_percent": cpu}
        for n, cpu in samples
    ]
    return _correlate_events("a", 5.0, events, node_id=node_id)


@pytest.mark.parametrize("named", ["cn1", "cn1.delta.example.edu"])
def test_a_profile_covers_only_the_node_of_the_workflow(named):
    prof = _profile(named, ("cn1", 90.0), ("cn2", 0.0))
    assert prof["cpu_percent_avg"] == 90.0
    assert prof["n_samples"] == 1
    assert prof["nodes"] == ["cn1"]


def test_a_profile_without_a_node_of_its_own():
    prof = _profile(None, ("cn1", 90.0), ("cn2", 0.0))  # it does not say where it ran
    assert prof["cpu_percent_avg"] == 45.0 and sorted(prof["nodes"]) == ["cn1", "cn2"]
    prof = _profile("cn1", (None, 70.0))  # the sample does not say whose it is
    assert prof["cpu_percent_avg"] == 70.0 and prof["nodes"] == ["cn1"]
    assert _profile("cn1", ("cn2", 50.0)) == {}  # nothing measured on its node
