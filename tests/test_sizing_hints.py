"""A controller's spending limit is intent, not the final figure.

A spending limit is a cap, so the controller's amount is a floor: learning may
raise it, never lower it, because lowering a cap cancels work that was meant to
be allowed.  LaunchRequest.exact turns that off, for a run deliberately unlike
its type.
"""

from __future__ import annotations

from aucam import LaunchRequest, SchedulingPolicy
from aucam.scheduler import Allocation, SizingContext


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
        raised_resources={},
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
