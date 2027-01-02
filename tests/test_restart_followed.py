"""Programs that AuCaM follows after a restart: silent, paused, or done with.

A type with ``survives_restart`` keeps its program running while AuCaM is away.
These tests are about what the next run makes of it.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from aucam import (
    CampaignBudget,
    CampaignCheckpoint,
    CampaignController,
    CampaignDecision,
    CampaignManager,
    CampaignSpec,
    PolicyResult,
    WorkflowConfig,
    WorkflowReport,
    checkpoint_path,
    read_checkpoint,
    write_checkpoint,
)
from aucam.checkpoint import ActiveWorkflowRecord

from .engine import engine
from .test_adopted_cancel import Remote

WF = "kept.sim.1"
CANCEL, FINISH = CampaignDecision.CANCEL, CampaignDecision.FINISH
PAUSE, RESUME = CampaignDecision.PAUSE, CampaignDecision.RESUME


class Store(Remote):
    """Also remembers every signal sent, since a later write replaces one."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list = []

    async def write_signal(self, wf_id, decision) -> None:
        self.sent.append((wf_id, decision))
        await super().write_signal(wf_id, decision)


class Ctl(CampaignController):
    """Gives ``script[i]`` to the followed workflow in cycle i, then runs ``cycles`` in all."""

    def __init__(self, script: dict | None = None, cycles: int = 10**6) -> None:
        super().__init__()
        self.script, self.cycles, self.n = script or {}, cycles, 0
        self.results: list = []
        self.paused: list = []

    def decide(self, obs: dict) -> PolicyResult:
        self.n += 1
        self.paused.append(list(obs.get("paused") or []))
        told = self.script.get(self.n)
        decisions = {WF: told} if told and WF in obs["wf_types"] else {}
        return PolicyResult(decisions=decisions, terminate=self.n >= self.cycles)

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)


def _write(tmp_path, paused: bool = False) -> None:
    running = ActiveWorkflowRecord(WF, "sim", time.time() - 60, spending_limit={"cpu_hours": 9.0})
    write_checkpoint(
        checkpoint_path(str(tmp_path), "kept"),
        CampaignCheckpoint("kept", active=[running], paused_wf_ids=[WF] if paused else []),
    )


def _run(tmp_path, ctl, store, *, stale=0.3, grace=0.0, stop_after=None, feed=None):
    """One run of AuCaM over the checkpoint; returns what the new launches were given."""
    launched: list[dict] = []

    async def sim(flow, context) -> None:
        launched.append(context)

    spec = CampaignSpec(
        name="kept",
        budget=CampaignBudget(2, 2),
        controller=ctl,
        data_backend=store,
        workflows=[
            WorkflowConfig(
                name="sim",
                workflow=sim,
                spending_limit={"cpu_hours": 9.0},
                resources={"cpus": 1},
                survives_restart=True,
                supports_pause=True,
                launch_on_start=False,
                stale_timeout_s=stale,
                cancel_grace_s=grace,
            )
        ],
        checkpoint_dir=str(tmp_path),
        policy_interval_s=0.05,
        idle_exit_s=0.3,
    )

    async def go():
        async with engine() as flow:
            cm = ctl.manager = CampaignManager(flow)
            task = asyncio.create_task(cm.run(spec))
            feeder = asyncio.create_task(feed(store)) if feed else None
            if stop_after is not None:
                await asyncio.sleep(stop_after)
                cm.stop()
            outcome = await asyncio.wait_for(task, timeout=20)
            if feeder:
                feeder.cancel()
            return outcome

    return asyncio.run(go()), launched


def _report(age: float = 0.0, **kw) -> WorkflowReport:
    return WorkflowReport(WF, 1.0, {"cpu_hours": 0.001}, time.time() - age, **kw)


# ── it died with AuCaM ───────────────────────────────────────────────────────


@pytest.mark.parametrize("age", [0.0, 3600.0])
def test_a_program_that_died_runs_again_however_long_aucam_was_away(tmp_path, age) -> None:
    """A last report older than stale_timeout_s used to get it cancelled, not rerun."""
    store, ctl = Store(), Ctl()
    store.reports[WF] = _report(age)
    _write(tmp_path)
    _, launched = _run(tmp_path, ctl, store)
    assert [c["recovered_from"] for c in launched] == [WF]
    assert [r.returncode for r in ctl.results] == [-1, 0]


def test_a_program_that_lives_is_not_run_again_for_an_old_report(tmp_path) -> None:
    store, ctl = Store(), Ctl()
    store.reports[WF] = _report(3600.0)
    _write(tmp_path)

    async def feed(s: Store) -> None:
        for _ in range(12):
            await asyncio.sleep(0.05)
            s.reports[WF] = _report()
        s.reports[WF] = _report(done=True, returncode=0)

    _, launched = _run(tmp_path, ctl, store, feed=feed)
    assert launched == [] and store.sent == []
    assert [(r.workflow_id, r.returncode) for r in ctl.results] == [(WF, 0)]


# ── it was paused ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("age", [0.0, 3600.0])
def test_a_paused_program_stays_paused_over_a_restart(tmp_path, age) -> None:
    store, ctl = Store(), Ctl()
    store.reports[WF] = _report(age)
    _write(tmp_path, paused=True)
    _, launched = _run(tmp_path, ctl, store, stop_after=1.2)  # four stale timeouts
    assert launched == [] and store.sent == []
    assert ctl.paused[-1] == [WF]


def test_a_paused_program_can_be_resumed_after_a_restart(tmp_path) -> None:
    store, ctl = Store(), Ctl({12: RESUME})
    store.reports[WF] = _report(3600.0)
    _write(tmp_path, paused=True)

    async def feed(s: Store) -> None:
        while (WF, RESUME) not in s.sent:
            await asyncio.sleep(0.01)
        s.reports[WF] = _report(done=True, returncode=0)

    _, launched = _run(tmp_path, ctl, store, feed=feed)
    assert launched == [] and store.sent == [(WF, RESUME)]
    assert [(r.workflow_id, r.returncode) for r in ctl.results] == [(WF, 0)]
    assert ctl.paused[0] == [WF]


def test_a_paused_program_that_died_runs_again_once_resumed(tmp_path) -> None:
    store, ctl = Store(), Ctl({5: RESUME})
    store.reports[WF] = _report()
    _write(tmp_path, paused=True)
    _, launched = _run(tmp_path, ctl, store)
    assert [c["recovered_from"] for c in launched] == [WF]


def test_a_paused_program_nobody_resumes_does_not_hold_the_campaign(tmp_path, caplog) -> None:
    """It may have died: with nothing else running, the wait for a RESUME has a limit."""
    store, ctl = Store(), Ctl()
    store.reports[WF] = _report()
    _write(tmp_path, paused=True)
    outcome, launched = _run(tmp_path, ctl, store, stale=0.1)
    assert outcome.exit_reason == "campaign_idle"
    assert [c["recovered_from"] for c in launched] == [WF]
    assert store.sent == [(WF, CANCEL)]  # in case it lives
    said = [r for r in caplog.records if "without one within" in r.getMessage()]
    assert len(said) == 1


def test_a_paused_program_waits_while_others_run(tmp_path) -> None:
    store, ctl = Store(), Ctl(cycles=40)
    store.reports[WF] = _report()
    _write(tmp_path, paused=True)
    other = ActiveWorkflowRecord("kept.sim.2", "sim", time.time())
    path = checkpoint_path(str(tmp_path), "kept")
    ckpt = read_checkpoint(path)
    ckpt.active.append(other)
    write_checkpoint(path, ckpt)

    async def feed(s) -> None:  # the other program goes on reporting
        while True:
            s.reports[other.wf_id] = WorkflowReport(other.wf_id, 1.0, {}, time.time())
            await asyncio.sleep(0.02)

    _, launched = _run(tmp_path, ctl, store, stale=0.1, feed=feed)
    assert launched == [] and ctl.paused[-1] == [WF]


def test_done_reported_just_before_aucam_stops_reaches_the_next_run(tmp_path) -> None:
    """The last policy cycle had not seen it, and stopping removed the report."""
    store = Store()
    store.reports[WF] = _report()
    _write(tmp_path)

    class StopsAfterDone(Ctl):
        def decide(self, obs: dict) -> PolicyResult:
            store.reports[WF] = _report(done=True, returncode=0)  # after it was read
            self.manager.stop()
            return super().decide(obs)

    _run(tmp_path, StopsAfterDone(), store, stale=30.0)
    assert WF in store.reports
    ctl = Ctl()
    _, launched = _run(tmp_path, ctl, store, stale=30.0)
    assert launched == []
    assert [(r.workflow_id, r.returncode) for r in ctl.results] == [(WF, 0)]


@pytest.mark.parametrize("grace", [0.0, 0.2])
def test_a_pause_outlives_two_restarts(tmp_path, grace) -> None:
    """PAUSE in one run, stop, run again, stop, run again: saved each time."""
    store = Store()
    store.reports[WF] = _report()
    _write(tmp_path)
    path = checkpoint_path(str(tmp_path), "kept")
    for ctl in (Ctl({1: PAUSE}), Ctl()):
        _, launched = _run(tmp_path, ctl, store, grace=grace, stop_after=0.8)
        assert launched == []
        ckpt = read_checkpoint(path)
        assert [r.wf_id for r in ckpt.active] == [WF]
        assert ckpt.paused_wf_ids == [WF]
    assert store.sent == [(WF, PAUSE)]  # stopping AuCaM sends it no CANCEL


def test_a_resumed_program_is_not_saved_as_paused(tmp_path) -> None:
    store = Store()
    store.reports[WF] = _report()
    _write(tmp_path)
    _run(tmp_path, Ctl({1: PAUSE, 3: RESUME}), store, stale=30.0, stop_after=0.6)
    assert read_checkpoint(checkpoint_path(str(tmp_path), "kept")).paused_wf_ids == []


# ── the controller is done with it ───────────────────────────────────────────


@pytest.mark.parametrize("grace", [0.0, 0.2])
@pytest.mark.parametrize("decision", [CANCEL, FINISH])
def test_a_followed_program_is_told_to_stop(tmp_path, decision, grace) -> None:
    store, ctl = Store(), Ctl({2: decision})
    store.reports[WF] = _report()
    _write(tmp_path)
    _run(tmp_path, ctl, store, stale=30.0, grace=grace)
    assert store.signals == {WF: CANCEL}
    assert [r.returncode for r in ctl.results] == [0 if decision is FINISH else -1]


@pytest.mark.parametrize("decision", [CANCEL, FINISH])
def test_a_program_that_stopped_leaves_no_signal_behind(tmp_path, decision) -> None:
    store, ctl = Store(), Ctl({2: decision})
    store.reports[WF] = _report()
    _write(tmp_path)

    async def feed(s: Store) -> None:
        while WF not in s.signals:
            await asyncio.sleep(0.01)
        s.reports[WF] = _report(done=True, returncode=0)

    _run(tmp_path, ctl, store, stale=30.0, grace=5.0, feed=feed)
    assert store.signals == {}
