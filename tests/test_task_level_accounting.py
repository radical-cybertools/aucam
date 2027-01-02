"""What AuCaM gets from engine telemetry: task counts, and task-level spending.

Task counts need only that the engine tags its task events, which it does, so
that test runs everywhere.  Charging a workflow from its tasks also needs each
event to carry the resources the task asked for, which no AsyncFlow backend does
today: that test is expected to fail, and will say so by passing if an engine
ever starts emitting them.
"""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import pytest

from aucam import (  # noqa: E402
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    WorkflowConfig,
    _asyncflow,
)
from tests.engine import program, run_campaign  # noqa: E402

SLEEP_S = 0.3


async def gpu_workflow(flow=None) -> None:
    """Python workflow submitting one AsyncFlow task that asks for 2 GPUs."""

    @flow.function_task
    async def step(task_description={"ranks": 2, "gpus_per_rank": 1}):  # noqa: B006
        await asyncio.sleep(SLEEP_S)

    await step()


@pytest.mark.xfail(
    reason="no AsyncFlow backend puts a task's requested resources on its task "
    "events, so spending falls back to resources x run time",
    strict=False,
)
def test_task_level_accounting_charges_requested_resources() -> None:
    spec = CampaignSpec(
        name="acct",
        budget=CampaignBudget(max_concurrent_workflows=2, max_concurrency_per_workflow=1),
        controller=CampaignController(goal_type="cmd", goal_n=1),
        workflows=[
            WorkflowConfig(
                name="gpu",
                workflow=gpu_workflow,
                # deliberately too many GPUs: task-level accounting must win over
                # resources × run time
                spending_limit={"gpu_hours": 100.0},
                resources={"cpus": 1, "gpus": 50},
            ),
            WorkflowConfig(
                name="cmd",
                workflow=program(
                    *(sys.executable, "-c", f"import time; time.sleep({SLEEP_S})"),
                    task_description={"ranks": 1, "cores_per_rank": 4},
                ),
                resources={"cpus": 4},
                spending_limit={"cpu_hours": 100.0},
            ),
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )
    outcome = asyncio.run(asyncio.wait_for(run_campaign(spec, enable_telemetry=True), timeout=60.0))
    spent = outcome.spent
    # gpu: 2 GPUs × ~0.3 s;  cmd: 4 cores × ~0.3 s  (generous bounds for CI jitter)
    assert 2 * SLEEP_S / 3600 * 0.8 <= spent.get("gpu_hours", 0.0) <= 2 * 3.0 / 3600
    assert 4 * SLEEP_S / 3600 * 0.8 <= spent.get("cpu_hours", 0.0) <= 4 * 3.0 / 3600


def test_task_counts_reach_the_controller() -> None:
    """With telemetry on, each policy cycle's observation carries AsyncFlow task
    counts; the running GPU task shows up as running."""
    seen: list[dict] = []

    class Recorder(CampaignController):
        def decide(self, obs):
            if obs.get("tasks") is not None:
                seen.append(obs["tasks"])
            return super().decide(obs)

    spec = CampaignSpec(
        name="counts",
        budget=CampaignBudget(max_concurrent_workflows=1, max_concurrency_per_workflow=1),
        controller=Recorder(launch=["gpu"], goal_type="gpu", goal_n=1),
        workflows=[
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="gpu",
                workflow=gpu_workflow,
            )
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )

    asyncio.run(asyncio.wait_for(run_campaign(spec, enable_telemetry=True), timeout=60.0))
    assert seen, "no observation carried task counts"
    assert set(seen[0]) == {"blocked", "waiting", "submitted", "running"}
    assert max(s["running"] for s in seen) >= 1


def test_hours_a_workflow_does_not_report_come_from_its_tasks(monkeypatch) -> None:
    """It reported its tokens only: its CPU hours are what its tasks measured, as charged."""
    subscribe = _asyncflow.subscribe

    def with_resources(telemetry, callback):
        """As an engine whose task events carry the CPUs each task asked for."""

        def relay(event) -> None:
            fields = ("event_type", "event_time", "task_id", "duration_seconds")
            copy = SimpleNamespace(**{f: getattr(event, f, None) for f in fields})
            copy.attributes = dict(getattr(event, "attributes", None) or {})
            if copy.task_id and str(copy.task_id).startswith("task."):
                copy.attributes["resources"] = {"cpus": 4}
            callback(copy)

        return subscribe(telemetry, relay)

    monkeypatch.setattr(_asyncflow, "subscribe", with_resources)
    results: list = []

    async def work(flow, reporter) -> None:
        @flow.function_task
        async def step():
            await asyncio.sleep(SLEEP_S)

        await step()
        await reporter.emit(metrics={"llm_tokens": 100})
        await asyncio.sleep(0.2)  # for the task's end event

    spec = CampaignSpec(
        name="tokens",
        budget=CampaignBudget(1, 1, spending={"cpu_hours": 10.0, "llm_tokens": 1000}),
        controller=CampaignController(goal_type="w", goal_n=1),
        workflows=[
            WorkflowConfig(
                name="w",
                workflow=work,
                resources={"cpus": 1},
                spending_limit={"cpu_hours": 1.0, "llm_tokens": 500},
                on_completion=results.append,
            )
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )
    outcome = asyncio.run(asyncio.wait_for(run_campaign(spec, enable_telemetry=True), timeout=60.0))
    (result,) = results
    assert result.spent["llm_tokens"] == outcome.spent["llm_tokens"] == 100
    assert outcome.spent["cpu_hours"] >= 4 * SLEEP_S / 3600 * 0.8
    assert result.spent["cpu_hours"] == pytest.approx(outcome.spent["cpu_hours"])
