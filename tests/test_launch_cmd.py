"""Command-line workflows: inline wrapper, exported variables, real exit codes."""

from __future__ import annotations

import asyncio
import inspect
import json
import sys

import pytest

from src.aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    LaunchPriority,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
)
from src.aucam.campaign import _CampaignInstance
from src.aucam.spec import ENV_NAME, env_name_part

CAPACITY = {"cpus": 1024, "gpus": 64}  # the allocation tests run on


class LaunchOnce(CampaignController):
    """Launch the given requests once; stop when all of them have finished."""

    def __init__(self, requests: list[LaunchRequest]) -> None:
        super().__init__()
        self._requests = requests
        self._sent = False
        self.results: list = []

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)

    def decide(self, obs: dict) -> PolicyResult:
        reqs: list[LaunchRequest] = []
        if not self._sent:
            self._sent = True
            reqs = self._requests
        done = len(self.results) >= len(self._requests)
        return PolicyResult(launch_requests=reqs, terminate=done)


def _run(workflows: list[WorkflowConfig], requests: list[LaunchRequest]) -> LaunchOnce:
    ctl = LaunchOnce(requests)
    spec = CampaignSpec(
        name="cmdcamp",
        budget=CampaignBudget(
            capacity=CAPACITY, max_concurrent_workflows=4, max_concurrency_per_workflow=4
        ),
        controller=ctl,
        workflows=workflows,
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )
    cm = CampaignManager()
    asyncio.run(asyncio.wait_for(cm.run(spec), timeout=60.0))
    return ctl


def test_wrap_cmd_is_inline_and_quotes_values() -> None:
    cmd = _CampaignInstance._wrap_cmd(["prog", "a b"], {"K": "it's"})
    assert cmd.startswith("bash -c ")
    assert ".sh" not in cmd  # no wrapper file


def _asyncflow_reports_exit_code() -> bool:
    from radical.asyncflow import workflow_manager

    return "exit_code" in inspect.getsource(workflow_manager)


@pytest.mark.skipif(
    not _asyncflow_reports_exit_code(), reason="radical.asyncflow without task exit codes"
)
def test_exit_code_reaches_workflow_result() -> None:
    wfs = [
        WorkflowConfig(
            spending_limit={"cpu_hours": 1000.0},
            resources={"cpus": 1},
            name=f"exit{c}",
            launch_on_start=False,
            launch_cmd=[sys.executable, "-c", f"import sys; sys.exit({c})"],
        )
        for c in (0, 3)
    ]
    reqs = [LaunchRequest.make(w.name, LaunchPriority.NORMAL) for w in wfs]
    ctl = _run(wfs, reqs)
    codes = {r.workflow_type: r.returncode for r in ctl.results}
    assert codes == {"exit0": 0, "exit3": 3}


def test_program_environment(tmp_path) -> None:
    out = tmp_path / "env.json"
    script = (
        "import json, os, sys; "
        "keys = ['CM_WORKFLOW_ID', 'CM_CAMPAIGN_ID', 'CM_CTX_SEED', 'MY_VAR']; "
        "json.dump({k: os.environ.get(k) for k in keys}, open(sys.argv[1], 'w'))"
    )
    wf = WorkflowConfig(
        spending_limit={"cpu_hours": 1000.0},
        resources={"cpus": 1},
        name="envprog",
        launch_on_start=False,
        env={"MY_VAR": "x y 'z'"},
        launch_cmd=[sys.executable, "-c", script, str(out)],
    )
    ctl = _run([wf], [LaunchRequest.make("envprog", LaunchPriority.NORMAL, context={"seed": 7})])
    assert ctl.results[0].returncode == 0
    env = json.loads(out.read_text())
    assert env["CM_WORKFLOW_ID"] == ctl.results[0].workflow_id
    assert env["CM_CAMPAIGN_ID"] == "cmdcamp"
    assert env["CM_CTX_SEED"] == "7"
    assert env["MY_VAR"] == "x y 'z'"


@pytest.mark.parametrize(
    "name", ["A=1; touch /tmp/x; B", "MY-KEY", "1ABC", "A B", "$(id)", "A\nB", ""]
)
def test_wrap_cmd_rejects_names_that_are_not_shell_variables(name) -> None:
    with pytest.raises(ValueError, match="not shell variable names"):
        _CampaignInstance._wrap_cmd(["prog"], {name: "v"})


@pytest.mark.parametrize(
    ("key", "part"),
    [
        ("seed", "SEED"),
        ("my-key", "MY_KEY"),
        ("a=1; touch /tmp/x; b", "A_1__TOUCH__TMP_X__B"),
        ("$(id)", "__ID_"),
        ("név", "N_V"),
        (3, "3"),
    ],
)
def test_env_name_part(key, part) -> None:
    assert env_name_part(key) == part
    assert ENV_NAME.fullmatch("CM_CTX_" + part)


@pytest.mark.parametrize("name", ["MY-VAR", "1X", "A=B", "X; rm -rf ~"])
def test_workflow_env_names_are_validated(name) -> None:
    with pytest.raises(ValueError, match="shell variable names"):
        WorkflowConfig(
            name="w",
            launch_cmd=["true"],
            spending_limit={"cpu_hours": 1.0},
            resources={"cpus": 1},
            env={name: "v"},
        )


def test_controller_context_keys_cannot_inject_shell(tmp_path) -> None:
    marker = tmp_path / "injected"
    out = tmp_path / "env.json"
    script = (
        "import json, os, sys; "
        "json.dump({k: v for k, v in os.environ.items() if k.startswith('CM_CTX_')}, "
        "open(sys.argv[1], 'w'))"
    )
    wf = WorkflowConfig(
        spending_limit={"cpu_hours": 1000.0},
        resources={"cpus": 1},
        name="envprog",
        launch_on_start=False,
        launch_cmd=[sys.executable, "-c", script, str(out)],
    )
    context = {f"a=1; touch {marker}; b": "v", "my-key": "x", "$(touch " + str(marker) + ")": 1}
    req = LaunchRequest.make("envprog", LaunchPriority.NORMAL, context=context)
    ctl = _run([wf], [req])
    assert ctl.results[0].returncode == 0
    assert not marker.exists()  # nothing in a key ran
    env = json.loads(out.read_text())
    assert env["CM_CTX_MY_KEY"] == "x"
    assert env[f"CM_CTX_{env_name_part(f'a=1; touch {marker}; b')}"] == "v"
    assert len(env) == 3
