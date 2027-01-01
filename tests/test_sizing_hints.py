"""A controller's spending limit is intent, not the final figure.

A spending limit is a cap, so the controller's amount is a floor: learning may
raise it, never lower it, because lowering a cap cancels work that was meant to
be allowed.  LaunchRequest.exact turns that off, for a run deliberately unlike
its type.
"""

from __future__ import annotations

import asyncio
import logging

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    LaunchRequest,
    SchedulingPolicy,
    WorkflowConfig,
)
from aucam.scheduler import Allocation, SizingContext
from tests.engine import run_campaign


def _ctx(**kw) -> SizingContext:
    base = dict(
        proposal=Allocation(),
        learned_cost={},
        remaining={},
        queued=1,
        learned_resources={},
        requested=Allocation(),
        start=Allocation(),
        raised={},
    )
    base.update(kw)
    return SizingContext(**base)


def _size(request, ctx):
    return SchedulingPolicy().size(request, ctx)


# ── Spending: the controller's amount is a floor ──────────────────────────────


def test_learning_may_raise_a_spending_limit():
    alloc = _size(
        LaunchRequest.make("sim", spending_limit={"cpu_hours": 1.0}),
        _ctx(
            requested=Allocation(spending_limit={"cpu_hours": 1.0}),
            learned_cost={"cpu_hours": 4.0},
        ),
    )
    assert alloc is not None
    assert alloc.spending_limit["cpu_hours"] == 5.0  # 4 * 1.25


def test_learning_never_lowers_a_spending_limit():
    """Lowering a cap cancels a run the controller meant to allow."""
    alloc = _size(
        LaunchRequest.make("sim", spending_limit={"cpu_hours": 10.0}),
        _ctx(
            requested=Allocation(spending_limit={"cpu_hours": 10.0}),
            learned_cost={"cpu_hours": 1.0},
        ),
    )
    assert alloc is not None
    assert alloc.spending_limit["cpu_hours"] == 10.0


def test_exact_pins_the_spending_limit_too():
    alloc = _size(
        LaunchRequest.make("sim", spending_limit={"cpu_hours": 1.0}, exact=True),
        _ctx(
            requested=Allocation(spending_limit={"cpu_hours": 1.0}),
            learned_cost={"cpu_hours": 4.0},
        ),
    )
    assert alloc is not None
    assert alloc.spending_limit["cpu_hours"] == 1.0


def test_with_no_request_the_learned_amount_is_used_as_before():
    alloc = _size(
        LaunchRequest.make("sim"),
        _ctx(learned_cost={"cpu_hours": 4.0}, learned_resources={"cpus": 2.0}),
    )
    assert alloc is not None
    assert alloc.spending_limit["cpu_hours"] == 5.0
    assert alloc.resources["cpus"] == 3.0


def test_the_starting_values_still_apply_before_anything_is_learned():
    alloc = _size(
        LaunchRequest.make("sim"),
        _ctx(
            start=Allocation(spending_limit={"cpu_hours": 2.0}, resources={"cpus": 4}),
        ),
    )
    assert alloc is not None
    assert alloc.spending_limit["cpu_hours"] == 2.0
    assert alloc.resources["cpus"] == 4.0


# ── Resources: how far learning may raise them ────────────────────────────────


def _cpus(peak: float, start: float | None = 4, policy=None) -> float:
    ctx = _ctx(
        learned_resources={"cpus": peak},
        start=Allocation(resources={} if start is None else {"cpus": start}),
    )
    return (policy or SchedulingPolicy()).size(LaunchRequest.make("w"), ctx).resources["cpus"]


def test_a_run_that_uses_all_it_gets_stops_growing_at_twice_the_start():
    given = [4.0]
    for _ in range(20):
        given.append(_cpus(peak=given[-1]))  # it used everything it was given
    assert given[1] == 5.0 and given[-1] == max(given) == 8.0


def test_measured_use_is_given_even_above_twice_the_start():
    """Runs that used 12 need 12, whatever was declared; only the margin is left out."""
    assert _cpus(peak=12) == 12.0
    assert _cpus(peak=11.5) == 12.0


def test_a_steady_use_is_sized_as_before():
    assert _cpus(peak=2) == 3.0
    assert _cpus(peak=4) == 5.0


def test_growth_can_be_set_and_needs_a_declared_start():
    policy = SchedulingPolicy()
    policy.max_growth = 4.0
    assert _cpus(peak=8, policy=policy) == 10.0
    assert _cpus(peak=8, start=None) == 10.0


def test_reaching_the_most_it_may_grow_to_is_said_once(caplog):
    async def greedy(flow, reporter, context) -> None:
        await reporter.emit(metrics={"cpus_in_use": context["resources"]["cpus"]})
        given.append(context["resources"]["cpus"])

    async def steady(flow, reporter) -> None:
        await reporter.emit(metrics={"cpus_in_use": 2})

    given: list[float] = []

    def config(name: str, workflow) -> WorkflowConfig:
        return WorkflowConfig(
            name=name,
            workflow=workflow,
            resources={"cpus": 2},
            spending_limit={"cpu_hours": 1.0},
        )

    for name, workflow in (("greedy", greedy), ("steady", steady)):
        spec = CampaignSpec(
            name=name,
            budget=CampaignBudget(1, 1),
            controller=CampaignController(launch=["w"], goal_type="w", goal_n=40),
            workflows=[config("w", workflow)],
            policy_interval_s=0.02,
        )
        with caplog.at_level(logging.WARNING, logger="aucam"):
            asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60))
        said = [r for r in caplog.messages if "max_growth" in r]
        assert len(said) == 1, name  # greedy says it, steady adds nothing
    assert max(given) == 4.0
