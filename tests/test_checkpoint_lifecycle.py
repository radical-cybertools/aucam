"""Checkpoint lifecycle: finished runs, thread-safe writes, aging, other versions.

R3 — a finished campaign's checkpoint was restored by the next run with the
     same name, which then did nothing.  Now it starts a new run; with
     CampaignSpec.learn_from_last_run it keeps what the last one learned.
R4 — policy-cycle checkpoints were serialized in a thread from live state.
M5 — a request's aged priority was lost in a checkpoint.
M6 — a checkpoint with fields this version does not know failed to load.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    LaunchPriority,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    checkpoint_path,
    read_checkpoint,
)
from aucam.campaign import _CampaignInstance, _request_record
from aucam.checkpoint import (
    CHECKPOINT_VERSION,
    FINISHED_EXIT_REASONS,
    CampaignCheckpoint,
    serialize_checkpoint,
    write_checkpoint,
)
from aucam.queue import WorkflowQueue
from tests.engine import run_campaign

H = 3600.0


async def sim(flow, reporter) -> None:
    await asyncio.sleep(0.03)
    await reporter.emit(score=0.5, metrics={"cpu_hours": 2.0 / H})


class RunN(CampaignController):
    """Run ``sim`` until ``n`` have completed in this run."""

    def __init__(self, n: int) -> None:
        super().__init__(launch=["sim"])
        self.n = n
        self.results: list = []
        self.learned: list[dict] = []

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)

    def decide(self, obs) -> PolicyResult:
        self.learned.append(obs["learned_cost"])
        res = super().decide(obs)
        res.terminate = len(self.results) >= self.n
        return res


def _spec(ctl, ckpt_dir: Path, name: str = "life", **kw) -> CampaignSpec:
    return CampaignSpec(
        name=name,
        budget=CampaignBudget(
            max_concurrent_workflows=1,
            max_concurrency_per_workflow=1,
            spending={"cpu_hours": 100 / H},
        ),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                name="sim",
                workflow=sim,
                spending_limit={"cpu_hours": 10 / H},
                resources={"cpus": 4},
            )
        ],
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
        min_cost_samples=1,
        checkpoint_dir=str(ckpt_dir),
        **kw,
    )


def _run(spec):
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))


# ── R3 ──────────────────────────────────────────────────────────────────────


def test_finished_run_is_marked_finished(tmp_path: Path) -> None:
    _run(_spec(RunN(2), tmp_path))
    ckpt = read_checkpoint(checkpoint_path(str(tmp_path), "life"))
    assert ckpt.finished and ckpt.exit_reason == "controller_terminate"


def test_next_run_after_a_finished_one_starts_from_scratch_by_default(tmp_path: Path) -> None:
    first = _run(_spec(RunN(2), tmp_path))
    assert first.completed == {"sim": 2}

    ctl = RunN(2)
    second = _run(_spec(ctl, tmp_path))
    assert second.completed == {"sim": 2}  # it ran again, counters from 0
    # This run's two workflows report 2.0 CPU-seconds each.  The bound is a range
    # rather than an equality because a third workflow can be launched in the
    # moment before the controller's terminate lands, and is then settled at
    # shutdown for the few milliseconds it held its 4 CPUs.  Carrying the first
    # run's spending over would put the total at 8.0.
    assert 4.0 / H <= second.spent["cpu_hours"] < 6.0 / H  # only this run's spending
    assert ctl.learned[0] == {}  # independent: nothing learned carried over
    assert len(list(tmp_path.glob("life.finished-*.json"))) == 1  # first run kept aside


def test_related_next_run_keeps_what_was_learned(tmp_path: Path) -> None:
    _run(_spec(RunN(2), tmp_path))
    ctl = RunN(2)
    second = _run(_spec(ctl, tmp_path, learn_from_last_run=True))
    assert second.completed == {"sim": 2}  # still a new run, counters from 0
    assert 4.0 / H <= second.spent["cpu_hours"] < 6.0 / H  # see the test above
    assert "sim" in ctl.learned[0]  # learned costs carried over


def test_interrupted_run_still_resumes(tmp_path: Path) -> None:
    # Exit reasons that mean "interrupted" leave the checkpoint resumable.
    assert "signal" not in FINISHED_EXIT_REASONS
    assert "external" not in FINISHED_EXIT_REASONS
    ckpt = CampaignCheckpoint(
        campaign_name="life", completed=7, spent={"cpu_hours": 1.0 / H}, exit_reason="signal"
    )
    write_checkpoint(checkpoint_path(str(tmp_path), "life"), ckpt)
    ctl = RunN(1)
    outcome = _run(_spec(ctl, tmp_path))
    assert outcome.spent["cpu_hours"] > 1.0 / H  # resumed: earlier spending counted
    assert not list(tmp_path.glob("life.finished-*.json"))


# ── R4 ──────────────────────────────────────────────────────────────────────


def test_checkpoint_text_round_trips(tmp_path: Path) -> None:
    ckpt = CampaignCheckpoint(campaign_name="x", completed=3, type_totals={"a": {"n": 1}})
    text = serialize_checkpoint(ckpt)
    path = tmp_path / "x.json"
    write_checkpoint(path, text)
    back = read_checkpoint(path)
    assert json.loads(text)["completed"] == 3
    assert (back.completed, back.type_totals) == (3, {"a": {"n": 1}})


def test_policy_cycle_checkpoints_reach_the_thread_as_text(tmp_path: Path, monkeypatch) -> None:
    kinds: list[type] = []
    real = _CampaignInstance._write_ckpt

    def spy(self, seq, path, ckpt):
        kinds.append(type(ckpt))
        return real(self, seq, path, ckpt)

    monkeypatch.setattr(_CampaignInstance, "_write_ckpt", spy)
    _run(_spec(RunN(2), tmp_path))
    # Every cycle's checkpoint is text; only the final one (written in the
    # loop, synchronously) is a CampaignCheckpoint.
    assert kinds.count(CampaignCheckpoint) == 1
    assert kinds.count(str) >= 1


# ── M5 ──────────────────────────────────────────────────────────────────────


def test_a_checkpoint_keeps_the_priority_a_request_was_made_with() -> None:
    q = WorkflowQueue(age_threshold_s=0.0)
    req = LaunchRequest.make("sim", LaunchPriority.NORMAL)
    req.enqueued_at = time.time() - 10
    q.push(req)
    q._apply_aging()
    [queued] = q.candidates()
    record = _request_record(queued)
    # Its age is kept, so it ages again after a restart.
    assert (record.priority, record.enqueued_at) == ("NORMAL", req.enqueued_at)


# ── M6 ──────────────────────────────────────────────────────────────────────


def test_checkpoint_with_unknown_fields_still_restores(tmp_path: Path, caplog) -> None:
    path = checkpoint_path(str(tmp_path), "life")
    write_checkpoint(path, CampaignCheckpoint(campaign_name="life", completed=1))
    data = json.loads(path.read_text())
    data["queue"] = [
        {
            "workflow_type": "sim",
            "priority": "normal",
            "enqueued_at": time.time(),
            "context": {},
            "requester": "test",
            "added_later": 1,
        }
    ]
    data["goals"] = [
        {"name": "g", "metric": "score", "threshold": 9.0, "direction": "maximize", "weight": 2}
    ]
    data["allocations"] = [
        {
            "workflow_id": "old",
            "workflow_type": "sim",
            "outcome": "completed",
            "wall_time_s": 1.0,
            "new_field": True,
        }
    ]
    path.write_text(json.dumps(data))
    with caplog.at_level("WARNING", logger="aucam.checkpoint"):
        outcome = _run(_spec(RunN(1), tmp_path))
    assert outcome.completed.get("sim", 0) >= 1
    assert "unknown fields ignored" in caplog.text


def test_checkpoint_from_a_newer_version_is_set_aside(tmp_path: Path) -> None:
    path = checkpoint_path(str(tmp_path), "life")
    ckpt = CampaignCheckpoint(campaign_name="life", completed=50, version=CHECKPOINT_VERSION + 1)
    write_checkpoint(path, ckpt)
    outcome = _run(_spec(RunN(1), tmp_path))
    assert outcome.completed == {"sim": 1}  # a fresh run
    assert len(list(tmp_path.glob(f"life.v{CHECKPOINT_VERSION + 1}-*.json"))) == 1


@pytest.mark.parametrize("text", ["{not json", '{"campaign_name": "life", "queue": [{"bad": 1}]}'])
def test_an_unreadable_checkpoint_is_set_aside_not_overwritten(
    tmp_path: Path, caplog, text
) -> None:
    path = checkpoint_path(str(tmp_path), "life")
    path.write_text(text)
    with caplog.at_level("ERROR"):
        outcome = _run(_spec(RunN(1), tmp_path))
    assert outcome.completed == {"sim": 1}  # a fresh run
    (kept,) = tmp_path.glob("life.unreadable-*.json")
    assert kept.read_text() == text
    assert str(kept) in caplog.text
