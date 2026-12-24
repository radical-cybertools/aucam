"""B0 — dimensions other than CPU/GPU hours (e.g. llm_tokens) are charged from
the workflow's reports, also when its CPU/GPU hours come from task telemetry."""

from __future__ import annotations

import asyncio
import logging

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    PolicyResult,
    WorkflowConfig,
    WorkflowReporter,
)
from aucam.campaign import _CampaignInstance
from tests.engine import run_campaign

CAPACITY = {"cpus": 1024, "gpus": 64}  # the allocation tests run on


async def agent(flow, reporter: WorkflowReporter) -> None:
    await asyncio.sleep(0.03)
    await reporter.emit(score=1.0, metrics={"llm_tokens": 1500, "cpu_hours": 0.01})


class N(CampaignController):
    def __init__(self, n: int) -> None:
        super().__init__(launch=["agent"])
        self.n = n
        self.results = []

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)

    def decide(self, obs: dict) -> PolicyResult:
        res = super().decide(obs)
        res.terminate = len(self.results) >= self.n
        return res


def _run(ctl, spending):
    spec = CampaignSpec(
        name="dims",
        budget=CampaignBudget(
            capacity=CAPACITY,
            max_concurrent_workflows=1,
            max_concurrency_per_workflow=1,
            spending=spending,
        ),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="agent",
                workflow=agent,
            )
        ],  # nothing declared
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
    )
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))


def test_reported_dimension_of_the_campaign_limit_is_charged(caplog):
    ctl = N(2)
    with caplog.at_level(logging.INFO, logger="aucam"):
        out = _run(ctl, {"llm_tokens": 1e6})
    assert out.spent["llm_tokens"] == 3000
    assert ctl.results[0].spent["llm_tokens"] == 1500
    assert "llm_tokens=1500" in caplog.text  # [SPEND] wf_done
    assert "spent_llm_tokens=" in caplog.text  # [SPEND] campaign


def test_task_charged_workflow_still_gets_other_dimensions(monkeypatch, caplog):
    # Pretend AsyncFlow telemetry charged this workflow's CPU/GPU per task.
    orig = _CampaignInstance._launch

    def launch(self, request, alloc=None):
        orig(self, request, alloc)
        for wf_id in self._active:
            if wf_id in self._task_level:
                continue
            self._task_level.add(wf_id)
            self._task_usage.setdefault(wf_id, {"cpu_hours": 0.5})
            # _on_task_event charges the ledger as each task event arrives;
            # fabricating _task_usage without that would leave the campaign
            # charged nothing for CPU hours, which no real run does.
            self._allocator.record(self.name, {"cpu_hours": 0.5})

    monkeypatch.setattr(_CampaignInstance, "_launch", launch)
    ctl = N(1)
    with caplog.at_level(logging.WARNING, logger="aucam.campaign"):
        out = _run(ctl, {"llm_tokens": 1e6})
    r = ctl.results[0]
    # The workflow's own report comes first, for every dimension it names.
    assert r.spent == {"cpu_hours": 0.01, "llm_tokens": 1500}
    assert out.spent["llm_tokens"] == 1500
    # The campaign keeps what the task events charged as they arrived: 0.5.
    # So its total and this workflow's figure disagree -- which is exactly what
    # a workflow misreporting its spending looks like, and is said below.
    assert out.spent["cpu_hours"] == pytest.approx(0.5)
    # The two sources disagreeing is still said: one of the numbers is wrong.
    assert any(
        "reports cpu_hours=0.01" in m.getMessage() and "measured 0.5" in m.getMessage()
        for m in caplog.records
    )
