"""A campaign waits for all of its goals: the Goals and goal_type / goal_n."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    Goal,
    PolicyResult,
    WorkflowConfig,
)
from aucam.adr import ADRController
from aucam.checkpoint import CampaignCheckpoint, checkpoint_path, write_checkpoint

from .engine import run_campaign


async def work(flow, reporter) -> None:
    await reporter.emit(score=1.0, metrics={"m": 5.0, "cpu_hours": 0.01})
    await asyncio.sleep(0.01)


def goal(name: str, threshold: float, count: int = 1) -> Goal:
    return Goal(name, metric="m", threshold=threshold, direction="maximize", count=count)


class WithGoals(CampaignController):
    def __init__(self, goals: list[Goal], goal_n: int | None = None) -> None:
        super().__init__(launch=["sim"], goal_type="sim" if goal_n else None, goal_n=goal_n)
        self._declared = goals

    def goals(self) -> list[Goal]:
        return self._declared


def _run(controller: CampaignController, spending: float = 1.0, **kw):
    spec = CampaignSpec(
        name="goals",
        budget=CampaignBudget(1, 1, spending={"cpu_hours": spending}),
        controller=controller,
        workflows=[
            WorkflowConfig(
                name="sim", workflow=work, spending_limit={"cpu_hours": 0.02}, resources={"cpus": 1}
            )
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
        **kw,
    )
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60))


@pytest.mark.parametrize(
    ("goals", "goal_n", "at_least"),
    [
        pytest.param([goal("one", 1), goal("six", 1, 6)], None, 6, id="two-goals"),
        pytest.param([goal("six", 1, 6)], 2, 6, id="count-first"),
        pytest.param([goal("one", 1)], 6, 6, id="goal-first"),
        pytest.param([], 3, 3, id="count-alone"),
        pytest.param([goal("one", 1)], None, 1, id="goal-alone"),
    ],
)
def test_the_campaign_waits_for_every_goal(goals, goal_n, at_least) -> None:
    outcome = _run(WithGoals(goals, goal_n))
    assert outcome.exit_reason == "goals_satisfied"
    assert outcome.goal_reached
    assert outcome.completed["sim"] >= at_least


@pytest.mark.parametrize(
    "controller",
    [
        pytest.param(lambda: WithGoals([goal("never", 99)], 2), id="goal-never-met"),
        pytest.param(lambda: WithGoals([goal("one", 1)], 1000), id="count-never-met"),
    ],
)
def test_one_unmet_goal_keeps_the_campaign_going(controller) -> None:
    outcome = _run(controller(), spending=0.15)
    assert outcome.exit_reason == "spending_limit"
    assert not outcome.goal_reached
    assert outcome.completed["sim"] > 2


def test_terminate_ends_the_campaign_with_goals_unmet() -> None:
    class Stops(WithGoals):
        seen: list[list[str]] = []

        def decide(self, obs: dict) -> PolicyResult:
            self.seen.append(obs["goals_unmet"])
            result = super().decide(obs)
            result.terminate = self.is_goal_reached()
            return result

    controller = Stops([goal("never", 99)], 2)
    outcome = _run(controller)
    assert outcome.exit_reason == "controller_terminate"
    assert not outcome.goal_reached
    assert controller.seen[-1] == ["never"]


def test_adr_count_waits_for_the_goals() -> None:
    class Policy:
        stop = False

        async def decide(self, obs: dict) -> SimpleNamespace:
            return SimpleNamespace(stop=self.stop)

    policy = Policy()
    controller = ADRController(policy, goal_type="sim", goal_n=1)
    controller.completed["sim"] = 1

    def terminates(unmet: list[str]) -> bool:
        return asyncio.run(controller.decide_async({"goals_unmet": unmet})).terminate

    assert not terminates(["g"])
    assert terminates([])
    policy.stop = True  # the ADR policy's own stop ends the campaign at once
    assert terminates(["g"])


class Changes(WithGoals):
    """Changes its goals once, in the cycle after `at` completions."""

    def __init__(self, goals, goal_n, at: int, add=(), remove=()) -> None:
        super().__init__(goals, goal_n)
        self.at, self.add, self.remove = at, list(add), list(remove)
        self.changed = False

    def decide(self, obs: dict) -> PolicyResult:
        result = super().decide(obs)
        if not self.changed and self.completed.get("sim", 0) >= self.at:
            self.changed = True
            result.goals, result.remove_goals = self.add, self.remove
        return result


@pytest.mark.parametrize(
    ("goal_n", "at"),
    [
        pytest.param(5, 2, id="before-the-count"),
        pytest.param(2, 2, id="in-the-cycle-that-reaches-the-count"),
    ],
)
def test_a_goal_added_during_the_run_is_waited_for(goal_n, at) -> None:
    controller = Changes([], goal_n, at, add=[goal("later", 1, 4)])
    outcome = _run(controller)
    assert controller.changed
    assert outcome.exit_reason == "goals_satisfied"
    assert outcome.completed["sim"] >= at + 4  # it counts from when it was added


def test_removing_the_last_unmet_goal_ends_the_campaign() -> None:
    outcome = _run(Changes([goal("never", 99)], 2, at=5, remove=["never"]))
    assert outcome.exit_reason == "goals_satisfied"
    assert outcome.goal_reached
    assert outcome.completed["sim"] >= 5


def test_the_built_in_rules_wait_too_when_decide_fails() -> None:
    class Broken(WithGoals):
        def decide(self, obs: dict) -> PolicyResult:
            raise RuntimeError("broken")

    outcome = _run(Broken([goal("six", 1, 6)], 2))
    assert outcome.controller_errors > 0
    assert outcome.exit_reason == "goals_satisfied"
    assert outcome.completed["sim"] >= 6


def test_a_restarted_campaign_waits_for_the_goal_still_unmet(tmp_path: Path) -> None:
    write_checkpoint(
        checkpoint_path(str(tmp_path), "goals"),
        CampaignCheckpoint(
            campaign_name="goals",
            goals=[
                {"name": "four", "metric": "m", "threshold": 1.0, "direction": "maximize"}
                | {"count": 4}
            ],
            controller_state={"completed": {"sim": 2}},  # goal_n is reached already
        ),
    )
    outcome = _run(WithGoals([], 2), checkpoint_dir=str(tmp_path))
    assert outcome.exit_reason == "goals_satisfied"
    assert outcome.completed["sim"] >= 6  # 2 before the restart, 4 for the goal
