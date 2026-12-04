"""The reason a stream dies is read from its future, and a run root carries its job.

**Both halves exist because of what two Delta jobs could not say.** `24974004` and `24981542`
each ran a resident ROME stream that died seconds in, and in both the campaign log, the job's
stdout and its stderr carried **no traceback at all** -- only
`WARNING radical.asyncflow.workflow_manager: task.000002 failed`.

The reason was never lost. `rome/stream.py:453-458` keeps the submission future on each
`StreamTask`; asyncflow's `handle_component_failure` does `component_fut.set_exception(...)` and
then logs only `"%s failed"`; the backend task dict is not retained and `TaskFailed` telemetry
carries `error_type="unknown"` with no message field. So `fut.exception()` is the only retrieval
point there is, and nothing ever retrieved it (asteer item 148).

These tests build fake `StreamTask`s rather than a `rome.Manager`, which needs Dragon. The seam
under test is who reads the future and what gets logged -- which is where the defect was.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
if str(ASD) not in sys.path:
    sys.path.insert(0, str(ASD))

import workflows  # noqa: E402


class _Task:
    """A `StreamTask` as far as the watcher is concerned: one attribute."""

    def __init__(self, fut):
        self.task_fut = fut


class _Stream:
    def __init__(self, tasks):
        self._tasks = list(tasks)

    def tasks_for(self, model_id):
        return list(self._tasks)


class _Manager:
    def __init__(self, tasks):
        self.stream = _Stream(tasks)


def _future(loop):
    return loop.create_future()


# ---------------------------------------------------------------------------
# the reason, which is the whole of item 148's recording half
# ---------------------------------------------------------------------------


def test_a_dead_stream_names_its_reason_with_a_traceback(caplog):
    """Criterion 3. The one thing two allocations failed to produce."""
    loop = asyncio.new_event_loop()
    try:
        fut = _future(loop)
        watched = workflows.watch_stream_tasks(_Manager([_Task(fut)]), "pocket_preorg")
        assert watched == 1

        with caplog.at_level("INFO"):
            fut.set_exception(ModuleNotFoundError("No module named 'rome_private'"))
            loop.run_until_complete(asyncio.sleep(0))
    finally:
        loop.close()

    dead = [r for r in caplog.records if "DIED" in r.getMessage()]
    assert dead, "a stream died and the log does not say so"
    assert dead[0].levelname == "ERROR"
    assert "ModuleNotFoundError" in dead[0].getMessage()
    assert "rome_private" in dead[0].getMessage()
    assert dead[0].exc_info is not None, (
        "without exc_info the traceback is lost again, which is the whole defect"
    )


def test_a_stream_that_merely_returns_is_also_reported(caplog):
    """A resident stream exists to outlive the campaign; finishing is failing at that.

    It raises nothing, so an exception-only watcher would call this health.
    """
    loop = asyncio.new_event_loop()
    try:
        fut = _future(loop)
        workflows.watch_stream_tasks(_Manager([_Task(fut)]), "pocket_preorg")
        with caplog.at_level("INFO"):
            fut.set_result(None)
            loop.run_until_complete(asyncio.sleep(0))
    finally:
        loop.close()

    said = [r for r in caplog.records if "RETURNED" in r.getMessage()]
    assert said and said[0].levelname == "ERROR"


def test_a_cancelled_stream_is_a_warning_and_not_an_error(caplog):
    """Cancellation is how AuCaM stops a resident workflow: expected, still worth saying."""
    loop = asyncio.new_event_loop()
    try:
        fut = _future(loop)
        workflows.watch_stream_tasks(_Manager([_Task(fut)]), "pocket_preorg")
        with caplog.at_level("INFO"):
            fut.cancel()
            loop.run_until_complete(asyncio.sleep(0))
    finally:
        loop.close()

    said = [r for r in caplog.records if "CANCELLED" in r.getMessage()]
    assert said and said[0].levelname == "WARNING"


def test_nothing_the_watcher_meets_can_end_a_run():
    """Criterion 4. A diagnostic that raises is worse than no diagnostic.

    `task_fut` is None on any `StreamTask` that crossed a process boundary --
    `__getstate__` nulls it on purpose (`rome/stream.py:281-287`) -- and a manager may not
    have a stream at all before `start()`.
    """
    assert workflows.watch_stream_tasks(_Manager([_Task(None)]), "pocket_preorg") == 0
    assert workflows.watch_stream_tasks(_Manager([]), "pocket_preorg") == 0

    class _NoStream:
        stream = None

    class _Raises:
        @property
        def stream(self):
            raise RuntimeError("the manager is not started")

    assert workflows.watch_stream_tasks(_NoStream(), "pocket_preorg") == 0
    assert workflows.watch_stream_tasks(_Raises(), "pocket_preorg") == 0


# ---------------------------------------------------------------------------
# the futures beside the status, which is the correction this episode owes
# ---------------------------------------------------------------------------


def test_the_futures_are_read_separately_from_the_ddict_status():
    """Criterion 5, and the reason the first diagnostic was not enough.

    In job 24981542 `report()` said `['STARTING']` while the task's future was FAILED, and
    the status-only line logged ONCE in thirty minutes because it logs on change and the
    status never changed. `status` is written inside the task body; `STARTING` is written by
    the driver before submit. A task that dies before its body runs leaves the two
    disagreeing, and THAT DISAGREEMENT is the diagnosis.
    """
    loop = asyncio.new_event_loop()
    try:
        dead, live = _future(loop), _future(loop)
        dead.set_exception(RuntimeError("boom"))
        manager = _Manager([_Task(dead), _Task(live), _Task(None)])
        assert workflows._stream_future_states(manager, "pocket_preorg") == \
            "FAILED,PENDING,NO-FUTURE"
        dead.exception()  # retrieved, so the loop does not complain at close
    finally:
        loop.close()


def test_the_health_line_carries_both_and_an_unbound_manager_is_silent():
    """`_stream_future_states` must answer for a manager that cannot be asked, not raise."""
    class _Raises:
        @property
        def stream(self):
            raise RuntimeError("not started")

    assert workflows._stream_future_states(_Raises(), "pocket_preorg") == ""
    source = (ASD / "workflows.py").read_text()
    assert "stream status %s futures %s" in source, (
        "the health line must carry the futures beside the status, so the pair "
        "FAILED/['STARTING'] is readable in one line"
    )


# ---------------------------------------------------------------------------
# item 151's campaign_manager half: a run root carries its job
# ---------------------------------------------------------------------------


def test_the_default_run_root_carries_the_job(monkeypatch):
    """Criterion 2b. `_asd/runs` had no job level, so only the Delta launcher was scoped."""
    import run_campaign

    monkeypatch.setenv("SLURM_JOB_ID", "24981542")
    assert run_campaign.default_run_root() == os.path.join("_asd", "runs", "24981542")

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    off_slurm = run_campaign.default_run_root()
    assert off_slurm.startswith(os.path.join("_asd", "runs", "local-")), off_slurm
    assert off_slurm != os.path.join("_asd", "runs"), (
        "a laptop run must still get a level of its own, or two of them collide"
    )


def test_an_explicit_run_root_gains_no_second_job_segment(monkeypatch):
    """`delta_sbatch.sh` passes `${ASD_ROOT}/runs` and ASD_ROOT already carries the job id.

    Appending another would give `asd-runs/24981542/runs/24981542`, which is not wrong but
    is a path nobody can predict when reading a log.
    """
    import run_campaign

    monkeypatch.setenv("SLURM_JOB_ID", "24981542")
    parser_default = run_campaign.default_run_root()
    assert parser_default.count("24981542") == 1

    source = (ASD / "run_campaign.py").read_text()
    assert 'ap.add_argument("--run-root", default=default_run_root()' in source, (
        "the job level belongs in the DEFAULT; an explicit --run-root must pass through"
    )


def test_the_campaign_declares_no_literal_unscoped_default():
    """The regression this would come back as: someone restores the bare string."""
    source = (ASD / "run_campaign.py").read_text()
    code = "\n".join(line.split("#", 1)[0] for line in source.splitlines())
    assert '"--run-root", default="_asd/runs"' not in code
