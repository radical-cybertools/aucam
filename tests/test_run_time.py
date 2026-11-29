"""Run time vs. launch time (B7), monotonic durations (M4), telemetry split (B8).

B7 — resources × time was charged from launch, so a command-line workflow
     was charged (and could hit its limit or max_wall_time_s) while its task
     still waited in the backend's queue.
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


def test_nothing_is_charged_before_the_block_starts() -> None:
    inst = _inst()
    time.sleep(0.05)
    assert inst.run_seconds() == 0.0
    assert inst.launch_seconds() >= 0.05


def test_python_block_runs_from_its_start() -> None:
    inst = _inst()
    time.sleep(0.05)  # waiting to be scheduled: not charged
    inst.mark_block_started()
    time.sleep(0.05)
    assert 0.04 <= inst.run_seconds() < inst.launch_seconds()


def test_command_line_workflow_waits_for_its_task() -> None:
    inst = _inst()
    inst.waits_for_task = True
    inst.mark_block_started()  # the block only submitted the task
    time.sleep(0.05)
    assert inst.run_seconds() == 0.0  # task still queued in the backend
    inst.mark_running()  # TaskStarted, or its first report
    time.sleep(0.05)
    assert 0.04 <= inst.run_seconds() < 0.1


def test_unknown_start_is_charged_from_block_start_at_the_end() -> None:
    # No TaskStarted and no report ever arrived: charge from the block's start
    # rather than nothing.
    inst = _inst()
    inst.waits_for_task = True
    inst.mark_block_started()
    time.sleep(0.05)
    assert inst.run_seconds() == 0.0
    assert inst.run_seconds(final=True) >= 0.05


def test_mark_running_with_an_event_time_and_first_call_wins() -> None:
    inst = _inst(started_at=time.time() - 10)
    inst.mark_running(at_wall=time.time() - 4)
    assert 3.9 <= inst.run_seconds() <= 4.5
    inst.mark_running()  # later calls change nothing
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
