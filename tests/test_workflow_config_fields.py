"""Tests for WorkflowConfig fields: defaults, required and removed ones."""

from __future__ import annotations

import asyncio

import pytest

from aucam import (
    WorkflowConfig,
    WorkflowReporter,
)

# ── Workers ───────────────────────────────────────────────────────────────────


async def simple_worker(flow, reporter: WorkflowReporter) -> None:
    for i in range(3):
        await asyncio.sleep(0.05)
        await reporter.emit(score=0.8, metrics={"iter": i})


async def background_worker(flow) -> None:
    await asyncio.sleep(0.3)


# ── Unit tests (no CM needed) ─────────────────────────────────────────────────


def test_new_field_defaults() -> None:
    wfc = WorkflowConfig(
        spending_limit={"cpu_hours": 1000.0},
        resources={"cpus": 1},
        name="w",
        workflow=simple_worker,
    )
    assert wfc.stale_timeout_s is None


# ── Required and removed fields ─────────────────────────────────────────────


async def _noop(flow, reporter) -> None:
    pass


def test_spending_limit_is_required():
    """resources used to be required too; it is optional now, and a type that
    declares neither it nor cost_rate is warned about instead (test_cost_rate.py)."""
    with pytest.raises(ValueError, match="spending_limit is required"):
        WorkflowConfig(name="w", workflow=_noop, resources={"cpus": 1})
    # Neither resources nor cost_rate: accepted, and only warned about.
    WorkflowConfig(name="w", workflow=_noop, spending_limit={"cpu_hours": 1.0})
    with pytest.raises(ValueError, match="no wall_hours"):
        WorkflowConfig(
            name="w",
            workflow=_noop,
            spending_limit={"cpu_hours": 1.0, "wall_hours": 2.0},
            resources={"cpus": 1},
        )


def test_declared_spending_is_rejected_with_a_hint():
    with pytest.raises(ValueError, match="declared_spending was removed"):
        WorkflowConfig(
            name="w",
            workflow=_noop,
            declared_spending={"cpu_hours": 1.0},
            spending_limit={"cpu_hours": 1.0},
            resources={"cpus": 1},
        )


@pytest.mark.parametrize(
    "old",
    [{"launch_cmd": ["./sim"]}, {"env": {"A": "1"}}, {"task_description": {"ranks": 4}}],
)
def test_command_line_fields_are_rejected_with_a_hint(old):
    kw = {"workflow": _noop, "spending_limit": {"cpu_hours": 1.0}, "resources": {"cpus": 1}}
    with pytest.raises(ValueError, match="executable_task"):
        WorkflowConfig(name="w", **kw, **old)


def test_the_old_name_of_workflow_is_rejected_with_a_hint():
    with pytest.raises(ValueError, match="use workflow="):
        WorkflowConfig(
            name="w", **{"block": _noop}, spending_limit={"cpu_hours": 1.0}, resources={"cpus": 1}
        )


def test_a_workflow_must_accept_flow():
    async def no_flow(reporter) -> None: ...

    async def only_kwargs(**kw) -> None: ...

    for block in (no_flow, only_kwargs):
        with pytest.raises(ValueError, match="must accept a parameter named flow"):
            WorkflowConfig(
                name="w", workflow=block, spending_limit={"cpu_hours": 1.0}, resources={"cpus": 1}
            )
