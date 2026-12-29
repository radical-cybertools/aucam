"""Problems found by reading and stress-testing the finished code."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import threading
import time

import pytest

from aucam import (
    CampaignBudget,
    CampaignCheckpoint,
    CampaignController,
    CampaignDecision,
    CampaignManager,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    RhapsodyRedisBackend,
    WorkflowConfig,
    WorkflowDependency,
    WorkflowReport,
    checkpoint_path,
    read_checkpoint,
    write_checkpoint,
)
from aucam import _asyncflow as asyncflow
from aucam.campaign import _CampaignInstance
from aucam.checkpoint import ActiveWorkflowRecord

from .engine import engine, run_campaign
from .test_adopted_cancel import Remote


def _type(name: str, workflow, **kw) -> WorkflowConfig:
    kw = {"spending_limit": {"cpu_hours": 1.0}, "resources": {"cpus": 1}, **kw}
    return WorkflowConfig(name=name, workflow=workflow, **kw)


def _spec(controller, *workflows, **kw) -> CampaignSpec:
    kw = {"policy_interval_s": 0.05, "idle_exit_s": 0.3, "shutdown_timeout_s": 3.0, **kw}
    return CampaignSpec(
        name="c",
        budget=CampaignBudget(4, 4, spending={"cpu_hours": 10.0}),
        controller=controller,
        workflows=list(workflows),
        **kw,
    )


def _run(spec, **kw):
    return asyncio.run(asyncio.wait_for(run_campaign(spec, **kw), 20))


async def _quick(flow) -> None:
    pass


async def _stopped_after(spec: CampaignSpec, seconds: float):
    async with engine() as flow:
        cm = CampaignManager(flow)
        task = asyncio.create_task(cm.run(spec))
        await asyncio.sleep(seconds)
        cm.stop()
        return await asyncio.wait_for(task, 15)


# ── A data backend that stops answering ──────────────────────────────────────


@pytest.fixture()
def silent_redis(monkeypatch):
    """A server that takes connections and never answers."""
    monkeypatch.setattr("aucam.data_backend.REDIS_TIMEOUT_S", 0.5, raising=False)
    monkeypatch.setattr(_CampaignInstance, "BACKEND_TIMEOUT_S", 0.5, raising=False)
    server = socket.create_server(("127.0.0.1", 0))
    held: list[socket.socket] = []

    def accept() -> None:
        with contextlib.suppress(OSError):
            while True:
                held.append(server.accept()[0])

    threading.Thread(target=accept, daemon=True).start()
    yield f"127.0.0.1:{server.getsockname()[1]}"
    server.close()
    for sock in held:
        sock.close()


def test_stopping_works_when_redis_does_not_answer(silent_redis, tmp_path) -> None:
    async def job(flow) -> None:
        await asyncio.sleep(30)

    spec = _spec(
        CampaignController(),
        _type("job", job, cancel_grace_s=1.0),
        data_backend=RhapsodyRedisBackend(silent_redis),
        checkpoint_dir=str(tmp_path),
    )
    t0 = time.monotonic()
    out = asyncio.run(_stopped_after(spec, 0.5))
    assert out.exit_reason == "signal"
    assert time.monotonic() - t0 < 14
    assert len(read_checkpoint(checkpoint_path(tmp_path, "c")).active) == 1  # to resume


def test_a_campaign_goes_on_when_redis_does_not_answer(silent_redis, caplog) -> None:
    async def job(flow) -> None:
        await asyncio.sleep(0.2)

    spec = _spec(
        CampaignController(launch=["job"], goal_type="job", goal_n=3),
        _type("job", job, launch_on_start=False),
        data_backend=RhapsodyRedisBackend(silent_redis),
    )
    with caplog.at_level(logging.WARNING, logger="aucam"):
        out = _run(spec)
    assert out.exit_reason == "goals_satisfied" and out.completed["job"] >= 3
    assert "could not read the reports" in caplog.text


# ── A followed program that was told to stop ─────────────────────────────────


@pytest.mark.parametrize("how", [CampaignDecision.CANCEL, CampaignDecision.FINISH])
def test_a_program_told_to_stop_is_not_run_again(tmp_path, how) -> None:
    wf_id, ran = "c.sim.1", []

    class Stops(CampaignController):
        def decide(self, obs) -> PolicyResult:
            return PolicyResult(decisions=dict.fromkeys(obs["wf_types"], how))

    async def sim(flow) -> None:
        ran.append("again")

    store = Remote()
    store.reports[wf_id] = WorkflowReport(wf_id, 1.0, {"cpu_hours": 0.001}, time.time())
    running = ActiveWorkflowRecord(wf_id, "sim", time.time() - 5, spending_limit={"cpu_hours": 1.0})
    write_checkpoint(checkpoint_path(str(tmp_path), "c"), CampaignCheckpoint("c", active=[running]))
    out = _run(
        _spec(
            Stops(),
            _type(
                "sim",
                sim,
                survives_restart=True,
                launch_on_start=False,
                cancel_grace_s=5.0,
                stale_timeout_s=0.5,
            ),
            data_backend=store,
            checkpoint_dir=str(tmp_path),
        )
    )
    assert ran == []
    ended = out.completed if how == CampaignDecision.FINISH else out.cancelled
    assert ended == {"sim": 1}


# ── User code that returns something odd ─────────────────────────────────────


@pytest.mark.parametrize(
    "bad",
    [
        LaunchRequest.make("job", resources={"cpus": "four"}),
        LaunchRequest.make("job", spending_limit={"cpu_hours": "a lot"}),
        LaunchRequest.make("job", context="seed=1"),
        LaunchRequest.make("job", priority="URGENT"),
        "job",
    ],
    ids=["resources", "spending_limit", "context", "priority", "not a request"],
)
def test_a_malformed_request_costs_only_itself(bad) -> None:
    class Asks(CampaignController):
        asked = False

        def decide(self, obs) -> PolicyResult:
            requests = [] if self.asked else [bad, LaunchRequest.make("job")]
            self.asked = True
            return PolicyResult(launch_requests=requests)

    out = _run(_spec(Asks(), _type("job", _quick, launch_on_start=False)))
    assert out.exit_reason == "campaign_idle"
    assert out.completed == {"job": 1}
    assert any("launch request dropped" in why for why in out.failure_examples.values())


@pytest.mark.parametrize("summary", [{1: 2, "a": 3}, [1, 2], "all good"])
def test_any_summary_is_written(tmp_path, summary) -> None:
    class Sums(CampaignController):
        def get_summary(self):
            return summary

    out = _run(_spec(Sums(), _type("job", _quick), summary_path=str(tmp_path / "s.txt")))
    assert out.completed == {"job": 1} and out.summary == summary
    assert "controller summary:" in (tmp_path / "s.txt").read_text()


# ── Pausing twice ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("answers", [True, False])
def test_each_pause_has_its_own_time_to_react(answers) -> None:
    pause, resume = CampaignDecision.PAUSE, CampaignDecision.RESUME
    plan = [(0.0, pause), (0.5, resume), (0.9, pause)]
    seen: list[CampaignDecision] = []

    class Pauses(CampaignController):
        t0, step = 0.0, 0

        def decide(self, obs) -> PolicyResult:
            result = PolicyResult()
            self.t0 = self.t0 or time.monotonic()
            for wf_id in obs["wf_types"]:
                if self.step < 3 and time.monotonic() - self.t0 >= plan[self.step][0]:
                    result.decisions[wf_id] = plan[self.step][1]
                    self.step += 1
            return result

    async def job(flow, reporter) -> None:
        end = time.monotonic() + 2.5
        while time.monotonic() < end:
            if answers and (signal := await reporter.poll()):
                seen.append(signal)
            await asyncio.sleep(0.35)

    out = _run(_spec(Pauses(), _type("job", job, supports_pause=True, pause_timeout_s=1.0)))
    if answers:
        assert seen == [pause, resume, pause]
        assert out.completed == {"job": 1}
    else:
        assert out.cancelled == {"job": 1}


# ── Restarts ─────────────────────────────────────────────────────────────────


def test_a_held_request_runs_when_its_dependency_is_gone(tmp_path) -> None:
    ran: list[str] = []

    async def first(flow) -> None:
        await asyncio.sleep(1)

    async def after(flow) -> None:
        ran.append("after")

    def spec(launch, dependencies) -> CampaignSpec:
        return _spec(
            CampaignController(launch=launch),
            _type("first", first),
            _type("after", after, launch_on_start=False),
            dependencies=dependencies,
            checkpoint_dir=str(tmp_path),
        )

    waits = [WorkflowDependency(source="first", target="after")]
    asyncio.run(_stopped_after(spec(["after"], waits), 0.4))
    assert ran == []
    _run(spec(None, []))
    assert ran == ["after"]


def test_model_usage_survives_a_restart(tmp_path) -> None:
    class Thinks(CampaignController):
        used = False

        def take_usage(self) -> dict[str, float]:
            tokens = 0.0 if self.used else 100.0
            self.used = True
            return {"llm_tokens": tokens}

    async def job(flow) -> None:
        await asyncio.sleep(0.8)

    def spec() -> CampaignSpec:
        return _spec(Thinks(), _type("job", job), checkpoint_dir=str(tmp_path))

    assert asyncio.run(_stopped_after(spec(), 0.4)).model_usage == {"llm_tokens": 100.0}
    assert _run(spec()).model_usage == {"llm_tokens": 200.0}


# ── Work done for nothing ────────────────────────────────────────────────────


@pytest.mark.parametrize("own_observe", [False, True])
def test_a_launch_rule_stops_asking_for_a_type_set_aside(own_observe) -> None:
    class Ctrl(CampaignController):
        if own_observe:

            def observe(self, queue_snapshot, budget, running=None, **kw) -> dict:
                return {"queue_snapshot": queue_snapshot, "budget": budget}

    async def broken(flow) -> None:
        raise ImportError("no module named 'sim'")

    async def slow(flow) -> None:
        await asyncio.sleep(1)

    out = _run(
        _spec(
            Ctrl(launch=["broken"]),
            _type("broken", broken, launch_on_start=False),
            _type("slow", slow),
        )
    )
    assert "broken" in out.quarantined
    assert out.quarantine_dropped <= 1


def test_the_event_file_is_not_read_while_the_events_are_in_memory(tmp_path, monkeypatch) -> None:
    reads = []
    monkeypatch.setattr(asyncflow, "telemetry_files", lambda *a: reads.append(a) or [])
    out = _run(
        _spec(CampaignController(launch=["q"], goal_type="q", goal_n=5), _type("q", _quick)),
        enable_telemetry=True,
        telemetry_checkpoint_dir=str(tmp_path),
    )
    assert out.completed["q"] >= 5
    assert reads == []
