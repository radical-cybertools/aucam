"""AuCaM depends on an engine only through ``aucam._asyncflow``."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import pytest

import aucam
from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    WorkflowConfig,
    _asyncflow,
)


class MiniEngine:
    """An engine with nothing of AsyncFlow but the two methods AuCaM needs."""

    def block(self, fn):
        def start(*, workflow_id, **kwargs):
            return asyncio.ensure_future(fn(**kwargs))

        return start

    def function_task(self, backend=None):
        if backend != "local":
            raise ValueError(f"no backend {backend!r}")
        return lambda fn: fn

    async def submit(self, value):
        await asyncio.sleep(0.01)
        return value


async def good(flow, reporter, context) -> None:
    await reporter.emit(score=await flow.submit(1.0), metrics={"cpu_hours": 0.01})


async def slow(flow) -> None:
    await asyncio.sleep(30)


async def broken(flow) -> None:
    raise RuntimeError("no")


def _type(name: str, workflow, **kw) -> WorkflowConfig:
    return WorkflowConfig(
        name=name, workflow=workflow, spending_limit={"cpu_hours": 1.0}, resources={"cpus": 1}, **kw
    )


def _run(workflows, controller):
    spec = CampaignSpec(
        name="mini",
        budget=CampaignBudget(4, 4, spending={"cpu_hours": 10.0}),
        controller=controller,
        workflows=workflows,
        policy_interval_s=0.05,
        idle_exit_s=0.3,
        shutdown_timeout_s=5.0,
    )
    return asyncio.run(asyncio.wait_for(CampaignManager(MiniEngine()).run(spec), 30))


def test_a_campaign_runs_on_another_engine() -> None:
    outcome = _run(
        [_type("good", good, backends=["local"])],
        CampaignController(launch=["good"], goal_type="good", goal_n=5),
    )
    assert outcome.exit_reason == "goals_satisfied"
    assert outcome.completed["good"] >= 5
    assert outcome.spent["cpu_hours"] == pytest.approx(0.01 * outcome.completed["good"])


def test_it_cancels_and_fails_workflows_on_another_engine() -> None:
    outcome = _run(
        [_type("slow", slow, max_wall_time_s=0.2), _type("broken", broken)], CampaignController()
    )
    assert outcome.cancelled == {"slow": 1} and outcome.failed == {"broken": 1}


def test_it_checks_the_backends_of_another_engine() -> None:
    with pytest.raises(ValueError, match="no backend 'gpu'"):
        _run([_type("good", good, backends=["gpu"])], CampaignController())


def _strings(path: Path) -> set[str]:
    """The string constants of a module, without its docstrings."""
    tree = ast.parse(path.read_text())
    docs = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
    }
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs
    }


def test_the_engines_names_are_in_one_module() -> None:
    names = {
        *_asyncflow.TASK_STATE_OF,
        *_asyncflow.TASK_END_EVENTS,
        _asyncflow.RESOURCE_UPDATE,
        _asyncflow._WORKFLOW_TAG,
        "block.",
    }
    package = Path(aucam.__file__).parent
    found = {
        path.name: used
        for path in sorted(package.glob("*.py"))
        if path.name != "_asyncflow.py" and (used := names & _strings(path))
    }
    assert found == {}
