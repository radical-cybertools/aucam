"""Every workflow has a spending limit: an amount that cannot limit is not one."""

from __future__ import annotations

import asyncio
import math

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
)

from .engine import run_campaign


async def _nothing(flow) -> None: ...


@pytest.mark.parametrize("amount", [0.0, -1.0, math.nan])
def test_a_type_cannot_have_such_a_limit(amount) -> None:
    with pytest.raises(ValueError, match="must be above 0"):
        WorkflowConfig(name="sim", workflow=_nothing, spending_limit={"cpu_hours": amount})


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("amount", [0.0, -1.0, math.nan])
def test_in_a_request_the_types_limit_applies(amount, exact, caplog) -> None:
    given: list[dict] = []

    async def sim(flow, reporter, context) -> None:
        given.append(context["spending_limit"])
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.1})

    class Once(CampaignController):
        def decide(self, obs: dict) -> PolicyResult:
            if given or obs["running"] or self.completed:
                return PolicyResult(terminate=bool(self.completed))
            limit = {"cpu_hours": amount}
            return PolicyResult(
                launch_requests=[LaunchRequest.make("sim", spending_limit=limit, exact=exact)]
            )

    spec = CampaignSpec(
        name="zero",
        budget=CampaignBudget(1, 1, spending={"cpu_hours": 50.0}),
        controller=Once(),
        workflows=[
            WorkflowConfig(
                name="sim",
                workflow=sim,
                spending_limit={"cpu_hours": 2.0},
                resources={"cpus": 1},
                launch_on_start=False,
            )
        ],
        policy_interval_s=0.05,
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=20))
    assert given[0] == {"cpu_hours": 2.0}
    assert "must be above 0" in caplog.text


def test_a_type_that_learned_a_cost_of_zero_keeps_its_limit() -> None:
    given: list[dict] = []

    async def sim(flow, reporter, context) -> None:
        given.append(context["spending_limit"])
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.1, "llm_tokens": 0})

    spec = CampaignSpec(
        name="learned_zero",
        budget=CampaignBudget(1, 1, spending={"cpu_hours": 50.0, "llm_tokens": 1e6}),
        controller=CampaignController(launch=["sim"], goal_type="sim", goal_n=5),
        workflows=[
            WorkflowConfig(
                name="sim", workflow=sim, spending_limit={"cpu_hours": 2.0, "llm_tokens": 100.0}
            )
        ],
        policy_interval_s=0.05,
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=20))
    assert given[-1]["llm_tokens"] == 100.0
    assert given[-1]["cpu_hours"] == pytest.approx(0.125)  # learned
