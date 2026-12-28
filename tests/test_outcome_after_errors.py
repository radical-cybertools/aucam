"""An error in the controller at the very end does not lose the campaign's outcome."""

from __future__ import annotations

import asyncio

from aucam import CampaignBudget, CampaignController, CampaignManager, CampaignSpec, WorkflowConfig

from .engine import engine


class BadSummary(CampaignController):
    def get_summary(self) -> dict:
        raise ZeroDivisionError("no scores")


class BadGoal(CampaignController):
    def is_goal_reached(self) -> bool:
        return self.completed["other"] > 1  # KeyError until one has completed


def _run(controller, tmp_path):
    async def sim(flow, reporter) -> None:
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.001})

    spec = CampaignSpec(
        name="errors",
        budget=CampaignBudget(1, 1, spending={"cpu_hours": 5.0}),
        controller=controller,
        workflows=[
            WorkflowConfig(
                name="sim", workflow=sim, spending_limit={"cpu_hours": 0.01}, resources={"cpus": 1}
            )
        ],
        policy_interval_s=0.05,
        idle_exit_s=0.2,
        summary_path=str(tmp_path),
    )

    async def go():
        async with engine() as flow:
            return await asyncio.wait_for(CampaignManager(flow).run(spec), timeout=20)

    return asyncio.run(go())


def test_get_summary_raises(tmp_path, caplog) -> None:
    outcome = _run(BadSummary(goal_type="sim", goal_n=1), tmp_path)
    assert outcome.exit_reason == "goals_satisfied"
    assert outcome.completed == {"sim": 1}
    assert outcome.summary == {}
    assert "get_summary() raised" in caplog.text
    assert (tmp_path / "errors_summary.txt").exists()


def test_is_goal_reached_raises(tmp_path, caplog) -> None:
    outcome = _run(BadGoal(), tmp_path)
    assert outcome.completed == {"sim": 1}
    assert not outcome.goal_reached
    assert "is_goal_reached() raised" in caplog.text
