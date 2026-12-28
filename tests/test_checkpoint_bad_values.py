"""A value that a checkpoint cannot hold must not cost the campaign anything else."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np

from aucam import CampaignBudget, CampaignController, CampaignSpec, Goal, WorkflowConfig

from .engine import run_campaign


class Launches(CampaignController):
    def __init__(self, context: dict | None = None) -> None:
        super().__init__(launch=["sim"])
        self.context = context or {}

    def goals(self) -> list[Goal]:
        return [Goal("good", "score", 0.9, "maximize", count=3)]

    def decide(self, obs: dict):
        result = super().decide(obs)
        for request in result.launch_requests:
            request.context = dict(self.context)
        return result


class BrokenState(Launches):
    def state(self):
        raise KeyError("boom")


def _run(tmp_path: Path, controller, name: str):
    async def sim(flow, reporter) -> None:
        await asyncio.sleep(0.05)
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.001})

    spec = CampaignSpec(
        name=name,
        budget=CampaignBudget(2, 2, spending={"cpu_hours": 5.0}),
        controller=controller,
        workflows=[
            WorkflowConfig(
                name="sim", workflow=sim, spending_limit={"cpu_hours": 0.01}, resources={"cpus": 1}
            )
        ],
        checkpoint_dir=str(tmp_path),
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )
    outcome = asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=20))
    return outcome, json.loads((tmp_path / f"{name}.json").read_text())


def test_a_context_that_is_not_json(tmp_path, caplog) -> None:
    context = {"path": Path("/data"), "seed": np.int64(7)}
    outcome, saved = _run(tmp_path, Launches(context), "bad_context")
    assert outcome.exit_reason == "goals_satisfied"
    assert saved["finished"]
    warnings = [r for r in caplog.records if "not JSON-serializable" in r.getMessage()]
    assert len(warnings) == 1  # said once, not in every cycle
    assert "'path'" in warnings[0].getMessage()


def test_the_rest_of_the_context_is_saved() -> None:
    from aucam import LaunchRequest
    from aucam.campaign import _request_record

    request = LaunchRequest.make("sim", context={"path": Path("/data"), "seed": np.int64(7)})
    assert _request_record(request).context == {"seed": 7}
    assert request.context["path"] == Path("/data")  # the workflow still gets it


def test_a_state_that_raises(tmp_path) -> None:
    outcome, saved = _run(tmp_path, BrokenState(), "bad_state")
    assert outcome.exit_reason == "goals_satisfied"
    assert saved["finished"]
    assert saved["controller_state"] is None
