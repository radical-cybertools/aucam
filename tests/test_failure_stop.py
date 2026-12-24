"""Ending a campaign whose runs keep failing (max_consecutive_failures), and the
startup warning for a workflow type whose spending limit exceeds the campaign's."""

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
from tests.engine import run_campaign

CAPACITY = {"cpus": 1024, "gpus": 64}  # the allocation tests run on


class UpTo(CampaignController):
    """Keeps launching "wf"; terminates after n finished runs (any outcome)."""

    def __init__(self, n: int) -> None:
        super().__init__(launch=["wf"])
        self.n = n
        self.results: list = []

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)

    def decide(self, obs: dict) -> PolicyResult:
        res = super().decide(obs)
        res.terminate = len(self.results) >= self.n
        return res


def _spec(block, ctl, *, stop=None, spending=None, limit=1000.0) -> CampaignSpec:
    return CampaignSpec(
        name="fails",
        budget=CampaignBudget(
            capacity=CAPACITY,
            max_concurrent_workflows=1,
            max_concurrency_per_workflow=1,
            spending=spending or {},
        ),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                name="wf",
                workflow=block,
                spending_limit={"cpu_hours": limit},
                resources={"cpus": 1},
            )
        ],
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
        max_consecutive_failures=stop,
    )


def _run(spec):
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))


async def broken(flow, reporter: WorkflowReporter) -> None:
    await asyncio.sleep(0.01)
    raise RuntimeError("broken workflow")


def test_stops_after_n_failures_in_a_row(caplog):
    ctl = UpTo(20)
    with caplog.at_level(logging.ERROR, logger="aucam"):
        out = _run(_spec(broken, ctl, stop=3))
    assert out.exit_reason == "consecutive_failures"
    assert not out.goal_reached
    assert out.failed.get("wf", 0) == 3
    assert out.cancelled.get("wf", 0) == 0  # nothing launched after the stop
    assert "3 workflows in a row failed" in caplog.text


def test_default_never_stops_for_failures():
    ctl = UpTo(5)
    out = _run(_spec(broken, ctl))
    assert out.exit_reason == "controller_terminate"
    assert out.failed.get("wf", 0) == 5


def test_a_success_resets_the_count():
    n = {"i": 0}

    async def every_other(flow, reporter: WorkflowReporter) -> None:
        n["i"] += 1
        await asyncio.sleep(0.01)
        if n["i"] % 2:
            raise RuntimeError("odd runs fail")
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.0})

    ctl = UpTo(8)
    out = _run(_spec(every_other, ctl, stop=2))
    assert out.exit_reason == "controller_terminate"
    assert out.failed.get("wf", 0) == 4 and out.completed.get("wf", 0) == 4


@pytest.mark.parametrize("bad", [0, -1])
def test_max_consecutive_failures_must_be_positive(bad):
    with pytest.raises(ValueError, match="max_consecutive_failures"):
        _spec(broken, UpTo(1), stop=bad)


def test_warns_when_one_run_limit_exceeds_the_campaign_budget(caplog):
    async def ok(flow, reporter: WorkflowReporter) -> None:
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.0})

    with caplog.at_level(logging.WARNING, logger="aucam"):
        out = _run(_spec(ok, UpTo(1), spending={"cpu_hours": 0.25}, limit=0.6))
    assert "workflow type 'wf' has spending_limit[cpu_hours]=0.6" in caplog.text
    assert "budget.spending[cpu_hours]=0.25" in caplog.text
    assert out.exit_reason == "spending_limit"  # what the warning predicts


def test_no_warning_when_the_limit_fits(caplog):
    async def ok(flow, reporter: WorkflowReporter) -> None:
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.0})

    with caplog.at_level(logging.WARNING, logger="aucam"):
        _run(_spec(ok, UpTo(1), spending={"cpu_hours": 5.0}, limit=0.6))
    assert "more than the campaign's whole budget" not in caplog.text


def test_checkpoint_of_a_failing_stop_is_not_finished(tmp_path):
    from aucam.checkpoint import checkpoint_path, read_checkpoint

    spec = _spec(broken, UpTo(20), stop=2)
    spec.checkpoint_dir = str(tmp_path)
    out = _run(spec)
    assert out.exit_reason == "consecutive_failures"
    ckpt = read_checkpoint(checkpoint_path(str(tmp_path), "fails"))
    assert ckpt is not None
    assert ckpt.finished is False  # the next run resumes, as after an interruption
