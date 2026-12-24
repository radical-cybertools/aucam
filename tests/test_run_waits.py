"""run() returns only when the campaign has finished: shut down, with nothing on
its way to the data backend, which the caller may destroy next."""

from __future__ import annotations

import asyncio
import logging

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignDecision,
    CampaignSpec,
    LocalDictBackend,
    WorkflowConfig,
)
from aucam.campaign import _CampaignInstance
from tests.engine import run_campaign


class SlowDeletes(LocalDictBackend):
    """Deleting a report takes a while, as it can over Redis or Dragon."""

    def __init__(self, seconds: float = 0.1, error: Exception | None = None) -> None:
        super().__init__()
        self.seconds, self.error = seconds, error
        self.started = self.finished = 0

    async def delete_report(self, wf_id: str) -> None:
        self.started += 1
        await asyncio.sleep(self.seconds)
        if self.error is not None:
            raise self.error
        await super().delete_report(wf_id)
        self.finished += 1


async def quick(flow, reporter) -> None:
    await reporter.emit(score=1.0)


def _wf(name: str, workflow, **kw) -> WorkflowConfig:
    return WorkflowConfig(
        name=name, workflow=workflow, spending_limit={"cpu_hours": 1.0}, resources={"cpus": 1}, **kw
    )


def _run(controller, workflows, **kw):
    spec = CampaignSpec(
        name="waits",
        budget=CampaignBudget(
            capacity={"cpus": 8}, max_concurrent_workflows=4, max_concurrency_per_workflow=4
        ),
        controller=controller,
        workflows=workflows,
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
        **kw,
    )

    async def main():
        out = await run_campaign(spec)
        # What the backend looks like the moment run() has returned.
        backend = spec.data_backend
        return out, (getattr(backend, "started", 0), getattr(backend, "finished", 0))

    return asyncio.run(asyncio.wait_for(main(), timeout=30.0))


def _three_quick() -> CampaignController:
    return CampaignController(launch=["w"], goal_type="w", goal_n=3)


def test_run_waits_for_its_last_deletes() -> None:
    out, (started, finished) = _run(_three_quick(), [_wf("w", quick)], data_backend=SlowDeletes())
    assert out.exit_reason == "goals_satisfied"
    assert started >= 3 and finished == started


def test_a_backend_that_hangs_does_not_hang_the_run(monkeypatch, caplog) -> None:
    monkeypatch.setattr(_CampaignInstance, "BACKEND_WRITES_TIMEOUT_S", 0.2)
    with caplog.at_level(logging.WARNING, logger="aucam"):
        out, _ = _run(_three_quick(), [_wf("w", quick)], data_backend=SlowDeletes(60.0))
    assert out.exit_reason == "goals_satisfied"
    assert "did not finish within 0.2 s" in caplog.text


def test_a_failed_delete_is_logged_and_does_not_fail_the_run(caplog) -> None:
    backend = SlowDeletes(0.0, ConnectionError("store is gone"))
    with caplog.at_level(logging.WARNING, logger="aucam"):
        out, _ = _run(_three_quick(), [_wf("w", quick)], data_backend=backend)
    assert out.exit_reason == "goals_satisfied"
    assert "store is gone" in caplog.text


def test_failures_in_a_row_leave_the_others_their_grace_period() -> None:
    saved: list = []

    async def saves_on_cancel(flow, reporter) -> None:
        await reporter.emit(score=1.0)
        while await reporter.poll() != CampaignDecision.CANCEL:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.5)
        saved.append(1)

    async def fails(flow) -> None:
        await asyncio.sleep(0.1)
        raise RuntimeError("no")

    out, _ = _run(
        CampaignController(),
        [_wf("saver", saves_on_cancel, cancel_grace_s=5.0), _wf("bad", fails)],
        max_consecutive_failures=1,
    )
    assert out.exit_reason == "consecutive_failures"
    assert saved == [1]
    assert out.cancelled == {"saver": 1}
