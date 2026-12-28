"""The goals are checked against the last workflow before the budget ends a campaign."""

from __future__ import annotations

import asyncio

import pytest

from aucam import CampaignBudget, CampaignController, CampaignSpec, Goal, WorkflowConfig

from .engine import run_campaign


class SlowToDecide(CampaignController):
    """decide() takes longer than a workflow, as one that awaits a model does."""

    def __init__(self, count: int) -> None:
        super().__init__(launch=["sim"])
        self.count = count

    def goals(self) -> list[Goal]:
        return [Goal("good", "score", 0.9, "maximize", count=self.count)]

    async def decide_async(self, obs: dict):
        await asyncio.sleep(0.4)
        return self.decide(obs)


def _run(controller, work, cost: float = 0.01, budget: float = 0.03):
    async def sim(flow, reporter) -> None:
        await work(reporter, cost)

    spec = CampaignSpec(
        name="end",
        budget=CampaignBudget(1, 1, spending={"cpu_hours": budget}),
        controller=controller,
        workflows=[
            WorkflowConfig(
                name="sim",
                workflow=sim,
                spending_limit={"cpu_hours": 0.01},
                resources={"cpus": 1},
                learn=False,
            )
        ],
        policy_interval_s=30.0,  # only completions wake the policy cycle
        shutdown_timeout_s=5.0,
    )
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=25))


async def _report(reporter, cost: float) -> None:
    await asyncio.sleep(0.05)
    await reporter.emit(score=1.0, metrics={"cpu_hours": cost})


@pytest.mark.parametrize("budget", [0.03, 0.035])  # used up exactly; too little left for one more
def test_a_goal_met_by_the_last_workflow_counts(budget) -> None:
    outcome = _run(SlowToDecide(3), _report, budget=budget)
    assert outcome.completed == {"sim": 3}
    assert outcome.exit_reason == "goals_satisfied"
    assert outcome.goal_reached


@pytest.mark.parametrize("budget", [0.03, 0.035])
def test_the_budget_still_ends_a_campaign_whose_goal_is_unmet(budget) -> None:
    outcome = _run(SlowToDecide(9), _report, budget=budget)
    assert outcome.completed == {"sim": 3}
    assert outcome.exit_reason == "spending_limit"
    assert not outcome.goal_reached


def test_a_controller_that_always_fails_does_not_keep_it_running() -> None:
    class Broken(SlowToDecide):
        async def decide_async(self, obs):
            raise RuntimeError("no")

        def is_goal_reached(self) -> bool:
            raise RuntimeError("no")

    outcome = _run(Broken(3), _report, budget=0.01)
    assert outcome.exit_reason == "spending_limit"
