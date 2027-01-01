"""An error in one decision does not lose the others, or end the campaign."""

from __future__ import annotations

import asyncio
import logging

import pytest

from aucam import (
    Allocation,
    CampaignBudget,
    CampaignController,
    CampaignDecision,
    CampaignSpec,
    CancelRule,
    LaunchRequest,
    LaunchRule,
    LocalDictBackend,
    PolicyResult,
    SchedulingPolicy,
    WorkflowConfig,
    WorkflowDependency,
)

from .engine import run_campaign

PAUSE, RESUME = CampaignDecision.PAUSE, CampaignDecision.RESUME


def _run(controller, workflow, wf=None, **kw):
    spec = CampaignSpec(
        name="errors",
        budget=CampaignBudget(1, 1),
        controller=controller,
        workflows=[
            WorkflowConfig(
                name="sim",
                workflow=workflow,
                spending_limit={"cpu_hours": 1.0},
                resources={"cpus": 1},
                **(wf or {}),
            )
        ],
        **{"policy_interval_s": 0.05, "idle_exit_s": 0.3, "shutdown_timeout_s": 5.0, **kw},
    )
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30))


async def quick(flow) -> None: ...


# ── A scheduling policy that fails ────────────────────────────────────────────


class _BadSelect(SchedulingPolicy):
    def select(self, candidates, ctx):
        raise KeyError("no such arm")


class _SelectsNonsense(SchedulingPolicy):
    def select(self, candidates, ctx):
        return ["sim"]


class _BadSize(SchedulingPolicy):
    def size(self, request, ctx):
        raise ZeroDivisionError("no history")


class _SizesNonsense(SchedulingPolicy):
    def size(self, request, ctx):
        return {"cpu_hours": 1.0}


class _SizesText(SchedulingPolicy):
    def size(self, request, ctx):
        return Allocation(spending_limit={"cpu_hours": "a lot"})


@pytest.mark.parametrize(
    "policy, method",
    [
        (_BadSelect(), "select"),
        (_SelectsNonsense(), "select"),
        (_BadSize(), "size"),
        (_SizesNonsense(), "size"),
        (_SizesText(), "size"),
    ],
)
def test_a_failing_policy_does_not_end_the_campaign(caplog, policy, method) -> None:
    limits = []

    async def sim(flow, context) -> None:
        limits.append(context["spending_limit"])

    controller = CampaignController(goal_type="sim", goal_n=5, launch=["sim"])
    outcome = _run(controller, sim, scheduling_policy=policy)
    assert outcome.exit_reason == "goals_satisfied"
    assert outcome.completed == {"sim": 5}
    assert limits[0] == {"cpu_hours": 1.0}
    said = [r for r in caplog.records if f"scheduling policy's {method}() failed" in r.message]
    assert 1 <= len(said) <= 3  # not once per free slot


# ── CancelRule ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("score", [{"loss": 2.0}, 2, 2.0, None])
def test_cancel_rule_takes_any_score(score) -> None:
    async def sim(flow, reporter) -> None:
        await reporter.emit(score=score)
        await asyncio.sleep(20)

    controller = CampaignController(rules=[CancelRule("sim", when=lambda r: True)])
    outcome = _run(controller, sim)
    assert outcome.cancelled == {"sim": 1}
    assert outcome.controller_errors == 0


# ── PAUSE and RESUME ──────────────────────────────────────────────────────────


class _Flaky(LocalDictBackend):
    """Refuses the first ``refuse`` signals."""

    def __init__(self, refuse: int) -> None:
        super().__init__()
        self.refuse = refuse
        self.sent: list[CampaignDecision] = []

    async def write_signal(self, wf_id, decision) -> None:
        if self.refuse > 0:
            self.refuse -= 1
            raise ConnectionError("store is away")
        self.sent.append(decision)
        await super().write_signal(wf_id, decision)


class _Script(CampaignController):
    """Decides ``script[n]`` for the only workflow in the n-th cycle that has a report."""

    def __init__(self, script: dict[int, CampaignDecision], launch_at: int | None = None) -> None:
        super().__init__()
        self.script, self.launch_at, self.n = script, launch_at, 0

    def decide(self, obs: dict) -> PolicyResult:
        result = PolicyResult()
        for wf_id in obs["live_reports"]:
            self.n += 1
            if self.n in self.script:
                result.decisions[wf_id] = self.script[self.n]
            if self.n == self.launch_at:
                result.launch_requests.append(LaunchRequest.make("sim"))
            break
        return result


async def _pausable(flow, reporter) -> None:
    await reporter.emit(score=1.0)
    while await reporter.poll() != PAUSE:
        await asyncio.sleep(0.01)
    await reporter.wait_for_resume()
    await asyncio.sleep(0.2)  # working, before its next report


def test_a_signal_that_could_not_be_sent_is_sent_later() -> None:
    backend = _Flaky(refuse=2)
    controller = _Script({1: PAUSE, 8: RESUME})
    outcome = _run(controller, _pausable, {"supports_pause": True}, data_backend=backend)
    assert outcome.completed == {"sim": 1}
    assert backend.sent == [PAUSE, RESUME]


def test_the_rest_of_the_cycle_is_kept_when_a_signal_fails() -> None:
    async def sim(flow, reporter) -> None:
        await reporter.emit(score=1.0)
        await asyncio.sleep(0.3)

    backend = _Flaky(refuse=1000)
    controller = _Script({1: PAUSE}, launch_at=1)
    outcome = _run(controller, sim, {"supports_pause": True}, data_backend=backend)
    assert outcome.completed == {"sim": 2}


def test_a_newer_decision_replaces_the_one_not_sent() -> None:
    async def sim(flow, reporter) -> None:
        await reporter.emit(score=1.0)
        await asyncio.sleep(0.6)

    backend = _Flaky(refuse=3)
    _run(_Script({1: PAUSE, 3: RESUME}), sim, {"supports_pause": True}, data_backend=backend)
    assert backend.sent == [RESUME]


def test_a_paused_workflow_is_not_stale() -> None:
    controller = _Script({1: PAUSE, 12: RESUME})
    outcome = _run(controller, _pausable, {"supports_pause": True, "stale_timeout_s": 0.3})
    # Paused for longer than 0.3 s, and 0.2 s of work after it.
    assert outcome.completed == {"sim": 1} and not outcome.cancelled


def test_it_can_be_stale_again_after_resume() -> None:
    async def sim(flow, reporter) -> None:
        await _pausable(flow, reporter)
        await asyncio.sleep(20)

    controller = _Script({1: PAUSE, 12: RESUME})
    outcome = _run(controller, sim, {"supports_pause": True, "stale_timeout_s": 0.3})
    assert outcome.cancelled == {"sim": 1}


# ── FINISH ────────────────────────────────────────────────────────────────────


def test_finish_counts_when_a_limit_is_passed_in_the_same_cycle() -> None:
    async def sim(flow, reporter) -> None:
        await reporter.emit(score=1.0, metrics={"cpu_hours": 5.0})  # over its limit of 1
        await asyncio.sleep(20)

    outcome = _run(_Script({1: CampaignDecision.FINISH}), sim)
    assert outcome.completed == {"sim": 1} and outcome.finished == {"sim": 1}
    assert not outcome.cancelled and outcome.budget_cancels == 0


# ── The data backend ──────────────────────────────────────────────────────────


def test_a_silent_data_backend_is_said_once(caplog) -> None:
    class Away(LocalDictBackend):
        reads = 0

        async def get_report(self, wf_id):
            self.reads += 1
            if 3 <= self.reads <= 8:
                raise ConnectionError("store is away")
            return await super().get_report(wf_id)

    async def sim(flow, reporter) -> None:
        await reporter.emit(score=1.0)
        await asyncio.sleep(0.8)

    caplog.set_level(logging.WARNING)
    outcome = _run(CampaignController(), sim, data_backend=Away())
    assert outcome.completed == {"sim": 1}
    said = [r.message for r in caplog.records if "data backend" in r.message]
    assert len(said) == 2
    assert "reports of 1 of 1 running" in said[0] and "store is away" in said[0]
    assert "answers again" in said[1]


def test_launch_rule_still_works_beside_a_cancel_rule_on_dict_scores() -> None:
    async def sim(flow, reporter) -> None:
        await reporter.emit(score={"loss": 2.0})
        await asyncio.sleep(20)

    rules = [CancelRule("sim", when=lambda r: r.score["loss"] > 1), LaunchRule("sim")]

    class Three(CampaignController):
        cancelled_n = 0

        def on_complete(self, result) -> None:
            super().on_complete(result)
            self.cancelled_n += 1

        def is_goal_reached(self) -> bool:
            return self.cancelled_n >= 3

    outcome = _run(Three(rules=rules), sim)
    assert outcome.cancelled["sim"] >= 3 and outcome.controller_errors == 0


# ── An observe() that returns nothing, and a request used twice ───────────────


@pytest.mark.parametrize("returned", [None, [], "obs"])
def test_observe_that_returns_no_dict_is_an_error_not_a_lost_cycle(returned, caplog) -> None:
    class Forgets(CampaignController):
        def observe(self, **kw):
            super().observe(**kw)
            return returned

    with caplog.at_level(logging.WARNING, logger="aucam"):
        outcome = _run(Forgets(launch=["sim"], goal_type="sim", goal_n=2), quick)
    assert outcome.exit_reason == "goals_satisfied" and outcome.completed == {"sim": 2}
    assert outcome.controller_errors > 0
    assert "observe() returned" in caplog.text


class _SameThrice(CampaignController):
    """Asks for three runs with one request object."""

    def __init__(self, over: int = 1, **kw) -> None:
        super().__init__(**kw)
        self.request, self.over, self.n = LaunchRequest.make("sim"), over, 0

    def decide(self, obs: dict) -> PolicyResult:
        self.n += 1
        done = self.completed.get("sim", 0) >= 3
        return PolicyResult(
            launch_requests=[self.request] * (3 // self.over) if self.n <= self.over else [],
            terminate=done,
        )


@pytest.mark.parametrize("over", [1, 3])
def test_one_request_object_asked_for_three_times_runs_three_times(over) -> None:
    outcome = _run(_SameThrice(over), quick, {"launch_on_start": False})
    assert outcome.completed == {"sim": 3}


def test_one_request_object_held_by_a_dependency_runs_as_often_as_asked() -> None:
    def config(name: str, **kw) -> WorkflowConfig:
        return WorkflowConfig(
            name=name,
            workflow=quick,
            spending_limit={"cpu_hours": 1.0},
            resources={"cpus": 1},
            **kw,
        )

    spec = CampaignSpec(
        name="held",
        budget=CampaignBudget(1, 1),
        controller=_SameThrice(),
        workflows=[config("first"), config("sim", launch_on_start=False)],
        dependencies=[WorkflowDependency("first", "sim")],
        policy_interval_s=0.02,
        idle_exit_s=0.5,
    )
    outcome = asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30))
    assert outcome.completed["sim"] == 3
