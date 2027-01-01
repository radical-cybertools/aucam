"""Ending a campaign whose runs keep failing (max_consecutive_failures), and the
startup warning for a workflow type whose spending limit exceeds the campaign's."""

from __future__ import annotations

import asyncio
import logging
import time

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
                learn=False,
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


# ── The wait before a failing type is launched again ──────────────────────────


class _Waits(CampaignController):
    """Keeps launching its types; ends the campaign after some seconds."""

    def __init__(self, types: list[str], seconds: float) -> None:
        super().__init__(launch=types)
        self.end = time.monotonic() + seconds

    def decide(self, obs: dict) -> PolicyResult:
        res = super().decide(obs)
        res.terminate = time.monotonic() >= self.end
        return res


def _failing(seconds: float, *, slots: int = 1, others: dict | None = None, report=False, **kw):
    """Launch times of a type that always fails, and the outcome."""
    at: list[float] = []

    async def bad(flow, reporter: WorkflowReporter) -> None:
        at.append(time.monotonic())
        if report:  # so it is never set aside
            await reporter.emit(score=0.1, metrics={"cpu_hours": 0.0})
        await asyncio.sleep(0.005)
        raise RuntimeError("broken workflow")

    blocks = {"bad": bad, **(others or {})}
    spec = CampaignSpec(
        name="waits",
        budget=CampaignBudget(slots, slots),
        controller=_Waits(list(blocks), seconds),
        workflows=[
            WorkflowConfig(
                name=n, workflow=b, spending_limit={"cpu_hours": 9.0}, resources={"cpus": 1}
            )
            for n, b in blocks.items()
        ],
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
        idle_exit_s=0.3,
        **kw,
    )
    out = _run(spec)
    return [t - at[0] for t in at], out


@pytest.mark.parametrize("report", [False, True])
def test_a_type_that_keeps_failing_waits_longer_each_time(report, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="aucam"):
        at, out = _failing(4.0, report=report)
    # At once after the first failure, then 1 s and 2 s after the last launch.
    assert len(at) == 4
    gaps = [b - a for a, b in zip(at, at[1:], strict=False)]
    assert gaps[0] < 0.5 and 0.95 <= gaps[1] < 1.6 and 1.95 <= gaps[2] < 2.6
    assert out.exit_reason == "controller_terminate"  # waiting is not being idle
    assert caplog.text.count("keeps failing: it waits") == 1


def test_the_wait_has_a_most_and_can_be_turned_off() -> None:
    at, _ = _failing(2.0, report=True, max_relaunch_wait_s=0.2)
    assert 8 <= len(at) <= 13
    at, _ = _failing(0.5, report=True, max_relaunch_wait_s=0)
    assert len(at) > 15


def test_one_round_of_failures_counts_once() -> None:
    at, _ = _failing(0.8, slots=4, report=True)
    assert len(at) == 2  # one in flight at a time, whatever the slots


def test_a_healthy_type_is_not_held_up_by_a_waiting_one() -> None:
    done: list[float] = []

    async def good(flow, reporter: WorkflowReporter) -> None:
        await asyncio.sleep(0.02)
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.0})
        done.append(time.monotonic())

    at, _ = _failing(2.5, others={"good": good}, report=True)
    assert len(at) <= 3 and len(done) > 30
    assert max(b - a for a, b in zip(done, done[1:], strict=False)) < 0.5


def test_a_success_ends_the_wait_and_long_runs_are_not_delayed() -> None:
    from aucam._finishing import _next_wait

    wait, launched = None, 0.0
    dues = []
    for _ in range(9):
        wait = _next_wait(wait, launched, launched + 0.1, most=60.0)
        dues.append(wait.due - launched)
        launched = max(wait.due, launched + 0.1)
    assert dues == pytest.approx([0, 1, 2, 4, 8, 16, 32, 60, 60])
    # Launched before the last failure was counted: part of the same round.
    assert _next_wait(wait, launched - 99, launched, most=60.0) is wait
    # It ran for an hour: the wait, from its launch, is long over.
    late = _next_wait(wait, launched, launched + 3600, most=60.0)
    assert late.due < launched + 3600


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf")])
def test_the_wait_must_be_a_finite_number(bad) -> None:
    with pytest.raises(ValueError, match="max_relaunch_wait_s"):
        _failing(0.1, max_relaunch_wait_s=bad)
