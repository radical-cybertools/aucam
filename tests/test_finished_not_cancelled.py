"""A program that had already finished was never cancelled (T2).

When a workflow's last report is the one that puts it over a limit, the
program has usually exited by the time AuCaM reads it, and neither its
future nor its exit code shows that yet.  AuCaM used to cancel it anyway
and file the run as "cancelled at its limit": the controller was told
returncode -1 for a program that exited 0, the campaign counted a
cancellation that never happened, and the next run's limit was raised by a
blind 25 % while the run's real cost -- the better figure, and the one the
sizing mechanism wants -- was discarded, because only successful runs teach
it.

A command-line program says it has finished with ``aucam-report done
--rc N`` (``Reporter().done(rc)`` in Python), and that is the only evidence
available in time.
"""

from __future__ import annotations

import asyncio
import time

from src.aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
)
from src.aucam._cancelling import _finished_itself
from src.aucam.campaign import _WorkflowInstance
from src.aucam.data_backend import LocalDictBackend
from src.aucam.reporter import WorkflowReport

H = 3600.0
LIMIT_CPU_S = 2.0
OVERSPEND_CPU_S = LIMIT_CPU_S * 20


def _inst(report: WorkflowReport | None) -> _WorkflowInstance:
    loop = asyncio.new_event_loop()
    try:
        fut = loop.create_future()
    finally:
        loop.close()
    inst = _WorkflowInstance(
        wf_id="w",
        workflow_type="t",
        future=fut,
        started_at=time.time(),
        request=LaunchRequest.make("t"),
        resources={"cpus": 1},
    )
    inst.last_report = report
    return inst


def _report(done: bool, at: float | None = None, returncode: int = 0) -> WorkflowReport:
    return WorkflowReport(
        wf_id="w",
        score=1.0,
        metrics={"cpu_hours": OVERSPEND_CPU_S / H},
        emitted_at=time.time() if at is None else at,
        iteration=1,
        done=done,
        returncode=returncode,
    )


# ── which reports count as "the program finished by itself" ─────────────────


def test_no_report_or_no_done_flag_is_not_a_finished_program() -> None:
    assert not _finished_itself(_inst(None))
    assert not _finished_itself(_inst(_report(done=False)))


def test_a_done_report_with_no_cancel_asked_is_a_finished_program() -> None:
    assert _finished_itself(_inst(_report(done=True)))


def test_a_finished_program_is_not_cancelled() -> None:
    """_cancel leaves it alone: there is nothing to cancel, and cancelling
    its block would only abort AuCaM's own read of that last report."""
    from types import SimpleNamespace

    from src.aucam._cancelling import CancelMixin

    class _Canceller(CancelMixin):
        def __init__(self) -> None:
            self.spec = SimpleNamespace(data_backend=None, cancel_grace_s=0.0)

        def _wf_config(self, _workflow_type):
            return SimpleNamespace(cancel_grace_s=None)

    async def go(report):
        inst = _inst(report)
        inst.future = asyncio.get_running_loop().create_future()
        await _Canceller()._cancel(inst)
        return inst

    done = asyncio.run(go(_report(done=True)))
    assert done.cancel_mode is None and not done.future.cancelled()

    # One that has not said so is cancelled as before.
    running = asyncio.run(go(_report(done=False)))
    assert running.cancel_mode == "forced" and running.future.cancelled()


# ── and what a campaign makes of one ────────────────────────────────────────


def _asked_to_stop_then_says_done(backend: LocalDictBackend):
    """Over its limit, then -- after AuCaM has asked it to stop -- done.

    P1: a workflow that stops because it was asked to counts as cancelled,
    whatever it reports on its way out.  Nothing consults the report once
    AuCaM has asked; this is here so that stays true.
    """

    async def wf(reporter) -> None:
        await reporter.emit(score=1.0, metrics={"cpu_hours": OVERSPEND_CPU_S / H})
        await asyncio.sleep(0.4)  # long enough for AuCaM to decide
        backend._store[reporter.wf_id] = WorkflowReport(
            wf_id=reporter.wf_id,
            score=1.0,
            metrics={"cpu_hours": OVERSPEND_CPU_S / H},
            emitted_at=time.time(),
            iteration=2,
            done=True,
            returncode=0,
        )

    return wf


def test_one_asked_to_stop_is_cancelled_even_if_it_then_reports_done() -> None:
    backend = LocalDictBackend()
    ctl = Collect(n=1)
    spec = CampaignSpec(
        name="asked",
        budget=CampaignBudget(
            capacity={"cpus": 8}, max_concurrent_workflows=1, max_concurrency_per_workflow=1
        ),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                name="sim",
                block=_asked_to_stop_then_says_done(backend),
                resources={"cpus": 1},
                spending_limit={"cpu_hours": LIMIT_CPU_S / H},
                cancel_grace_s=5.0,  # so it is asked, not killed outright
                launch_on_start=False,
            )
        ],
        data_backend=backend,
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
    )
    outcome = asyncio.run(asyncio.wait_for(CampaignManager().run(spec), timeout=60.0))
    first = ctl.results[0]
    assert first.returncode == -1 and first.cancel == "graceful"
    assert first.over_budget  # it was cancelled at its limit, so this stands
    assert outcome.budget_cancels == 1  # and that is what the campaign counts


class Collect(CampaignController):
    """Run `n` of them, each launched only once the previous has finished.

    Waiting for the previous result matters: the next run has to be sized
    after the last one was recorded, or a raised limit could not show up
    even if the bug were there.  Counting launches rather than asking what
    is running keeps that exact, however slow the machine is.
    """

    def __init__(self, n: int = 2) -> None:
        super().__init__()
        self.n, self.sent, self.results = n, 0, []

    def observe(self, queue_snapshot, budget, running=None, **kwargs):
        return {}

    def decide(self, obs: dict) -> PolicyResult:
        res = PolicyResult()
        if self.sent == len(self.results) and self.sent < self.n:
            self.sent += 1
            res.launch_requests = [LaunchRequest.make("sim")]
        res.terminate = len(self.results) >= self.n
        return res

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)

    def is_goal_reached(self) -> bool:
        return len(self.results) >= self.n


def _finished_but_still_held(backend: LocalDictBackend, linger_s: float):
    """A workflow whose program reports that it is over its limit and done.

    It then lingers, which is what AuCaM sees while it is still catching up
    with a program that has already gone: a done report, and a workflow it
    has not recorded yet.
    """

    async def wf(reporter) -> None:
        wf_id = reporter.wf_id
        # Written as `aucam-report done --rc 0` writes it: the spending it
        # used, and done/returncode saying the program has finished.  The
        # in-process reporter has no done(), so the test writes the report.
        backend._store[wf_id] = WorkflowReport(
            wf_id=wf_id,
            score=1.0,
            metrics={"cpu_hours": OVERSPEND_CPU_S / H},
            emitted_at=time.time(),
            iteration=1,
            done=True,
            returncode=0,
        )
        await asyncio.sleep(linger_s)

    return wf


def _run(linger_s: float = 0.3):
    backend = LocalDictBackend()
    ctl = Collect(n=2)
    spec = CampaignSpec(
        name="finished",
        budget=CampaignBudget(
            capacity={"cpus": 8}, max_concurrent_workflows=1, max_concurrency_per_workflow=1
        ),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                name="sim",
                block=_finished_but_still_held(backend, linger_s),
                resources={"cpus": 1},
                spending_limit={"cpu_hours": LIMIT_CPU_S / H},
                launch_on_start=False,
            )
        ],
        data_backend=backend,
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
    )
    outcome = asyncio.run(asyncio.wait_for(CampaignManager().run(spec), timeout=60.0))
    return ctl.results, outcome


def test_a_finished_program_over_its_limit_is_recorded_as_it_ended() -> None:
    first = _run()[0][0]
    assert first.returncode == 0  # not -1: nothing was cancelled
    assert first.cancel is None
    assert not first.over_budget
    assert first.spent["cpu_hours"] > first.spending_limit["cpu_hours"]  # it did go over


def test_no_cancellation_is_decided_for_it_at_all(caplog) -> None:
    # Deciding it again every cycle would log a warning and count a
    # cancellation each time, for a program that is already gone.
    with caplog.at_level("WARNING", logger="src.aucam.campaign"):
        _run()
    assert not [m for m in caplog.messages if "auto-cancel" in m], caplog.messages


def test_the_overage_is_still_on_the_record(caplog) -> None:
    # No warning was logged while it ran, so the finish says it once.
    with caplog.at_level("INFO", logger="src.aucam.campaign"):
        _run()
    said = [m for m in caplog.messages if "finished over its limit" in m]
    assert said, caplog.messages
    assert "cpu_hours=" in said[0]


def test_the_campaign_counts_no_cancellation_for_it() -> None:
    # The reason is counted where the cancellation happens, so one that was
    # decided and then not carried out leaves the counters alone.
    _, outcome = _run()
    assert outcome.budget_cancels == 0
    assert outcome.resource_cancels == 0
    assert outcome.cancelled == {}  # per type: nothing cancelled at all


def test_it_does_not_raise_the_next_run_s_limit() -> None:
    results, _ = _run()
    limits = [round(r.spending_limit["cpu_hours"] * H, 4) for r in results]
    assert limits == [LIMIT_CPU_S, LIMIT_CPU_S]  # no 25 % bump
