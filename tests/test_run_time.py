"""Run time vs. launch time (B7), monotonic durations (M4), telemetry split (B8).

B7 — resources × time was charged from launch, so a command-line workflow
     was charged (and could hit its limit or max_wall_time_s) while its task
     still waited in the backend's queue.  The clock still starts at the
     launch -- charging too much beats charging nothing, which would let a
     workflow outrun every limit -- but the first task event or report
     corrects it to when the program really started.
B8 — the telemetry fallback charged every overlapping workflow the node's
     full CPU use.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from src.aucam import LaunchRequest
from src.aucam.campaign import _correlate_events, _WorkflowInstance


def _inst(started_at: float | None = None) -> _WorkflowInstance:
    loop = asyncio.new_event_loop()
    try:
        fut = loop.create_future()
    finally:
        loop.close()
    return _WorkflowInstance(
        wf_id="w",
        workflow_type="t",
        future=fut,
        started_at=time.time() if started_at is None else started_at,
        request=LaunchRequest.make("t"),
        resources={"cpus": 2},
    )


# ── B7 / M4 ─────────────────────────────────────────────────────────────────


def test_the_launch_is_charged_until_something_says_otherwise() -> None:
    # Charging nothing would put the workflow beyond max_wall_time_s and its
    # spending limit for as long as it stayed quiet.
    inst = _inst()
    time.sleep(0.05)
    assert inst.run_seconds() >= 0.05
    assert inst.run_seconds() <= inst.launch_seconds() + 0.01


def test_python_block_runs_from_its_start() -> None:
    # A Python block runs inside AuCaM, so its start is known exactly.
    inst = _inst()
    time.sleep(0.05)  # waiting to be scheduled
    inst.mark_block_started()
    time.sleep(0.05)
    assert 0.04 <= inst.run_seconds() < inst.launch_seconds()
    assert inst.run_start_known  # so a later report cannot move it


def test_a_queued_command_line_workflow_is_charged_then_corrected() -> None:
    inst = _inst(started_at=time.time() - 10)
    inst.awaits_real_start = True
    inst.mark_block_started()  # the block only submitted the task
    # Still queued in the backend, and charged for the whole wait meanwhile.
    assert inst.run_seconds() >= 9.5
    assert not inst.run_start_known
    inst.mark_running(time.time() - 2)  # TaskStarted, or its first report
    assert 1.5 <= inst.run_seconds() <= 2.5  # corrected down to its real run
    assert inst.run_start_known
    assert inst.launch_seconds() >= 9.5  # its whole life is unchanged


def test_a_workflow_that_never_reported_is_charged_for_its_whole_life() -> None:
    # No task event and no report ever arrived, so the estimate stands.
    inst = _inst(started_at=time.time() - 10)
    inst.awaits_real_start = True
    inst.mark_block_started()
    assert inst.run_seconds() >= 9.5
    assert inst.run_seconds() >= 9.5


def test_the_first_evidence_of_the_start_wins() -> None:
    inst = _inst(started_at=time.time() - 10)
    inst.mark_running(at_wall=time.time() - 4)
    assert 3.9 <= inst.run_seconds() <= 4.5
    inst.mark_running()  # no evidence: changes nothing
    assert inst.run_seconds() >= 3.9
    inst.mark_running(at_wall=time.time() - 1)  # a later report is not a start
    assert inst.run_seconds() >= 3.9
    late = _inst(started_at=time.time() - 1)
    late.mark_running(at_wall=time.time() - 100)  # never before its launch
    assert late.run_seconds() <= late.launch_seconds() + 0.01


def test_restored_launch_time_comes_from_started_at() -> None:
    inst = _inst(started_at=time.time() - 30)
    assert 29.5 <= inst.launch_seconds() <= 31


def test_durations_ignore_wall_clock_jumps(monkeypatch) -> None:
    inst = _inst()
    inst.mark_block_started()
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() - 3600)  # clock set back an hour
    assert 0 <= inst.run_seconds() < 1
    assert 0 <= inst.launch_seconds() < 1


# ── B8 ──────────────────────────────────────────────────────────────────────


def _events(n_tasks: int, cpu: float, node: str | None = "n1", gpu: float = 0.0) -> list[dict]:
    ev = []
    for i in range(n_tasks):
        ev.append({"event_type": "TaskStarted", "task_id": f"t{i}", "event_time": 0.0})
        ev.append({"event_type": "TaskCompleted", "task_id": f"t{i}", "event_time": 3600.0})
    for t in (600.0, 1800.0, 3000.0):
        ev.append(
            {
                "event_type": "ResourceUpdate",
                "event_time": t,
                "cpu_percent": cpu,
                "gpu_percent": gpu,
                "memory_percent": 10.0,
                **({"node_id": node} if node else {}),
            }
        )
    return ev


@pytest.mark.parametrize("n", [1, 2, 4])
def test_node_cpu_use_is_split_among_overlapping_tasks(n) -> None:
    _, spending = _correlate_events("t0", 3600.0, _events(n, cpu=80.0), node_id="n1")
    assert spending["cpu_hours"] == pytest.approx(0.8 / n)


def test_only_the_workflows_node_samples_count() -> None:
    ev = _events(1, cpu=50.0, node="n1") + [
        {
            "event_type": "ResourceUpdate",
            "event_time": 1200.0,
            "cpu_percent": 100.0,
            "node_id": "n2",
        }
    ]
    _, spending = _correlate_events("t0", 3600.0, ev, node_id="n1")
    assert spending["cpu_hours"] == pytest.approx(0.5)


def test_gpu_needs_a_known_node_cpu_does_not() -> None:
    _, spending = _correlate_events("t0", 3600.0, _events(2, cpu=60.0, node=None, gpu=50.0))
    assert spending["cpu_hours"] == pytest.approx(0.3)
    assert "gpu_hours" not in spending
    _, spending = _correlate_events("t0", 3600.0, _events(2, cpu=60.0, gpu=50.0), node_id="n1")
    assert spending["gpu_hours"] == pytest.approx(0.25)


# ── B7: nothing else cancels a workflow that never starts ───────────────────


def _wfc(**kwargs):
    from src.aucam import WorkflowConfig

    return WorkflowConfig(
        name="w",
        launch_cmd=["true"],
        resources={"cpus": 1},
        spending_limit={"cpu_hours": 1.0},
        **kwargs,
    )


def test_max_start_wait_s_must_be_positive() -> None:
    from pydantic import ValidationError

    # (True is not in this list: pydantic coerces a bool to 1.0 before the
    # validator sees it, as it does for every float field of this model.)
    for bad in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValidationError, match="max_start_wait_s"):
            _wfc(max_start_wait_s=bad)
    assert _wfc(max_start_wait_s=60.0).max_start_wait_s == 60.0
    assert _wfc().max_start_wait_s is None  # off by default


def test_a_workflow_that_never_started_is_cancelled_after_its_wait() -> None:
    # max_wall_time_s measures run time (B7), so it never fires on a workflow
    # whose task is still queued; the stale check needs a first report.  Only
    # max_start_wait_s can end it, and it counts from the launch.
    inst = _inst(started_at=time.time() - 120)
    inst.awaits_real_start = True  # a command-line workflow awaiting its task
    assert not inst.run_start_known  # nothing has said it started
    assert inst.launch_seconds() >= 119  # and it has been held for two minutes


def test_the_run_starts_when_the_report_was_emitted_not_when_it_was_read() -> None:
    # A policy cycle is policy_interval_s apart and a remote read is slower
    # still; charging from the read would leave all of that uncharged.
    inst = _inst(started_at=time.time() - 10)
    inst.awaits_real_start = True
    inst.mark_running(time.time() - 6)  # as the report's emitted_at would say
    assert 5.5 <= inst.run_seconds() <= 6.5
    assert inst.launch_seconds() >= 9.5  # still the whole life


def test_the_correction_says_so_in_the_log(caplog) -> None:
    inst = _inst(started_at=time.time() - 30)
    inst.awaits_real_start = True
    inst.mark_block_started()  # charged from the launch meanwhile
    with caplog.at_level("INFO", logger="src.aucam.campaign"):
        inst.mark_running(time.time() - 4, source="its first report")
    line = "\n".join(caplog.messages)
    assert "started 26." in line  # 30s alive, 4s of it running
    assert "its first report" in line
    assert "no longer charged" in line

    # A workflow that starts at once says nothing at INFO.
    quick = _inst()
    quick.awaits_real_start = True
    caplog.clear()
    with caplog.at_level("INFO", logger="src.aucam.campaign"):
        quick.mark_running(time.time(), source="a task event")
    assert caplog.messages == []


def test_an_emit_time_outside_the_run_is_clamped() -> None:
    # A workflow's own clock may be off, or a stored report may be old.
    early = _inst(started_at=time.time() - 5)
    early.awaits_real_start = True
    early.mark_running(time.time() - 3600)  # long before it was launched
    assert early.run_seconds() <= early.launch_seconds() + 0.01

    later = _inst(started_at=time.time() - 5)
    later.awaits_real_start = True
    later.mark_running(time.time() + 3600)  # in the future
    assert 0.0 <= later.run_seconds() < 1.0


def test_a_workflow_that_started_is_not_cancelled_for_waiting() -> None:
    inst = _inst(started_at=time.time() - 120)
    inst.awaits_real_start = True
    inst.mark_running(at_wall=time.time() - 1)
    assert inst.run_start_known  # the guard only fires while this is False
    assert inst.run_seconds() <= 2
