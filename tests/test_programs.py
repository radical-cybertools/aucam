"""Programs run by a workflow: the variables they need, and their exit codes."""

from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
import sys

import pytest

from aucam import CampaignBudget, CampaignController, CampaignSpec, PolicyResult, WorkflowConfig
from aucam.spec import env_name_part
from tests.engine import program, run_campaign


class FirstResult(CampaignController):
    def __init__(self) -> None:
        super().__init__()
        self.results: list = []

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)

    def decide(self, obs: dict) -> PolicyResult:
        return PolicyResult(terminate=bool(self.results))


def _run(block):
    ctl = FirstResult()
    spec = CampaignSpec(
        name="prog camp's",
        budget=CampaignBudget(max_concurrent_workflows=1, max_concurrency_per_workflow=1),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                name="prog",
                workflow=block,
                spending_limit={"cpu_hours": 1.5},
                resources={"cpus": 2},
            )
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60.0))
    return ctl.results[0]


def test_cm_env_reaches_the_program(tmp_path) -> None:
    out = tmp_path / "env.json"
    script = (
        "import json, os, sys; "
        "json.dump({k: v for k, v in os.environ.items() if k.startswith('CM_')}, "
        "open(sys.argv[1], 'w'))"
    )
    result = _run(program(sys.executable, "-c", script, str(out)))
    assert result.returncode == 0
    assert json.loads(out.read_text()) == {
        "CM_WORKFLOW_ID": result.workflow_id,
        "CM_CAMPAIGN_ID": "prog camp's",
        "CM_SPENDING_LIMIT_CPU_HOURS": "1.5",
        "CM_RESOURCES_CPUS": "2.0",
        # Derived from resources: a program that reports its own spending
        # charges at the same rate AuCaM does.
        "CM_COST_RATE_CPU_HOURS": "2.0",
    }


def test_a_failed_program_fails_the_workflow() -> None:
    assert _run(program(sys.executable, "-c", "import sys; sys.exit(3)")).returncode == 1


@pytest.mark.parametrize(("code", "expected"), [(3, 3), (-9, 137)])
def test_the_exit_code_an_exception_carries_is_the_workflows(code, expected) -> None:
    async def block(flow) -> None:
        raise subprocess.CalledProcessError(code, "prog")

    assert _run(block).returncode == expected


def test_a_program_can_pass_on_its_exit_code() -> None:
    # As in docs/workflows.md, "Running a program".
    async def block(flow) -> None:
        @flow.executable_task
        async def run():
            return shlex.join([sys.executable, "-c", "import sys; sys.exit(7)"])

        task = run()
        try:
            await task
        except Exception as exc:
            raise subprocess.CalledProcessError(task.task["exit_code"], "sim") from exc

    assert _run(block).returncode == 7


def test_the_exit_code_of_rhapsodys_error_is_the_workflows() -> None:
    from rhapsody.api.errors import TaskExecutionError

    async def block(flow) -> None:
        raise TaskExecutionError("task.1", "failed", exit_code=5)

    assert _run(block).returncode == 5


@pytest.mark.parametrize(("key", "part"), [("cpu_hours", "CPU_HOURS"), ("$(id)", "__ID_")])
def test_env_name_part(key, part) -> None:
    assert env_name_part(key) == part
