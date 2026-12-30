"""CANCEL reaches a program that AuCaM follows after a restart."""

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
    LocalDictBackend,
    PolicyResult,
    WorkflowConfig,
    WorkflowReport,
    checkpoint_path,
    write_checkpoint,
)
from aucam.checkpoint import ActiveWorkflowRecord

from .engine import engine

WF = "kept.sim.1"


class Remote:
    """A store that outlives AuCaM; as with Redis, a report's removal takes its signal."""

    def __init__(self) -> None:
        self.reports: dict = {}
        self.signals: dict = {}

    def endpoint(self) -> str:
        return "host:1"

    def make_reporter(self, wf_id: str):
        return LocalDictBackend().make_reporter(wf_id)

    async def write_signal(self, wf_id, decision) -> None:
        await asyncio.sleep(0.01)
        self.signals[wf_id] = decision

    async def poll_signal(self, wf_id):
        return self.signals.get(wf_id)

    async def clear_signal(self, wf_id) -> None:
        self.signals.pop(wf_id, None)

    async def get_report(self, wf_id):
        return self.reports.get(wf_id)

    async def delete_report(self, wf_id) -> None:
        await asyncio.sleep(0.02)
        self.reports.pop(wf_id, None)
        self.signals.pop(wf_id, None)


class CancelsAll(CampaignController):
    def decide(self, obs: dict) -> PolicyResult:
        return PolicyResult(decisions=dict.fromkeys(obs["wf_types"], CampaignDecision.CANCEL))


def _run(
    tmp_path, controller, grace: float = 0.0, stop: bool = False, store: Remote | None = None
) -> Remote:
    async def sim(flow) -> None: ...

    store = store if store is not None else Remote()
    store.reports[WF] = WorkflowReport(WF, 1.0, {"cpu_hours": 0.001}, time.time())
    running = ActiveWorkflowRecord(WF, "sim", time.time() - 5, spending_limit={"cpu_hours": 1.0})
    write_checkpoint(
        checkpoint_path(str(tmp_path), "kept"), CampaignCheckpoint("kept", active=[running])
    )
    spec = CampaignSpec(
        name="kept",
        budget=CampaignBudget(1, 1),
        controller=controller,
        data_backend=store,
        workflows=[
            WorkflowConfig(
                name="sim",
                workflow=sim,
                spending_limit={"cpu_hours": 1.0},
                survives_restart=True,
                launch_on_start=False,
                cancel_grace_s=grace,
            )
        ],
        checkpoint_dir=str(tmp_path),
        policy_interval_s=0.05,
        idle_exit_s=0.2,
    )

    async def go() -> None:
        async with engine() as flow:
            cm = CampaignManager(flow)
            task = asyncio.create_task(cm.run(spec))
            if stop:
                await asyncio.sleep(0.5)
                cm.stop()
            await asyncio.wait_for(task, timeout=20)

    asyncio.run(go())
    return store


@pytest.mark.parametrize("grace", [0.0, 0.2])
def test_cancel_is_there_for_the_program_to_read(tmp_path, grace) -> None:
    assert _run(tmp_path, CancelsAll(), grace).signals == {WF: CampaignDecision.CANCEL}


class SlowClear(Remote):
    """A backend whose clear_signal costs as much as its other writes."""

    async def clear_signal(self, wf_id) -> None:
        await asyncio.sleep(0.05)
        self.signals.pop(wf_id, None)


@pytest.mark.parametrize("grace", [0.0, 0.2])
def test_a_slow_clear_does_not_erase_the_cancel(tmp_path, grace) -> None:
    # The CANCEL is written last so the program can read it.  Clearing the
    # stale signal used to be a second background task, so whichever write
    # landed last won: a clear that outlasted the delete and the write erased
    # the CANCEL.  Here the clear is as slow as the rest, which is what a real
    # backend's is.
    store = _run(tmp_path, CancelsAll(), grace, store=SlowClear())
    assert store.signals == {WF: CampaignDecision.CANCEL}


def test_stopping_aucam_does_not_stop_the_program(tmp_path) -> None:
    # The next run follows it again.
    assert _run(tmp_path, CampaignController(), stop=True).signals == {}
