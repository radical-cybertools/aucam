"""AuCaM embedded in a host process: signal handlers are optional, and goals
are met by the metrics successful workflows report (also after a restart)."""

from __future__ import annotations

import asyncio
import os
import signal

import pytest

from aucam import (
    CampaignBudget,
    CampaignCheckpoint,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    Goal,
    WorkflowConfig,
    checkpoint_path,
    write_checkpoint,
)
from aucam.campaign import _goal_key
from tests.engine import engine, run_campaign


def _spec(ctl, block, **kw) -> CampaignSpec:
    return CampaignSpec(
        name="emb",
        budget=CampaignBudget(
            capacity={"cpus": 64}, max_concurrent_workflows=2, max_concurrency_per_workflow=2
        ),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                spending_limit={"cpu_hours": 1.0},
                resources={"cpus": 1},
                name="w",
                workflow=block,
                launch_on_start=kw.pop("launch_on_start", True),
            )
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
        idle_exit_s=0.5,  # without a met goal the campaign ends idle
        **kw,
    )


def _run(spec):
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))


async def sleeper(flow, reporter) -> None:
    await reporter.emit(score=0.0)
    await asyncio.sleep(30)


def test_host_signal_handler_survives_run() -> None:
    async def main():
        async with engine() as flow:
            cm = CampaignManager(flow, install_signal_handlers=False)
            loop = asyncio.get_running_loop()
            loop.add_signal_handler(signal.SIGTERM, lambda: None)  # the host's
            loop.call_later(0.5, cm.stop)
            out = await asyncio.wait_for(cm.run(_spec(CampaignController(), sleeper)), 20.0)
            return out, loop.remove_signal_handler(signal.SIGTERM)

    out, still_installed = asyncio.run(main())
    assert out.exit_reason == "signal"
    assert still_installed


async def reports_m(flow, reporter) -> None:
    await reporter.emit(score=0.0, metrics={"m": 5.0})


async def reports_m_then_fails(flow, reporter) -> None:
    await reporter.emit(score=0.0, metrics={"m": 5.0})
    raise RuntimeError("workflow failed")


async def reports_score(flow, reporter) -> None:
    await reporter.emit(score=0.9)


async def no_metrics(flow, reporter) -> None:
    await reporter.emit(score=0.0)


class Goals(CampaignController):
    def __init__(self, goal: Goal) -> None:
        super().__init__()
        self._goal = goal

    def goals(self):
        return [self._goal]


M_GOAL = Goal("g", metric="m", threshold=4.0, direction="maximize")


@pytest.mark.parametrize(
    "block, goal, exit_reason",
    [
        (reports_m, M_GOAL, "goals_satisfied"),
        (reports_score, Goal("q", "score", 0.8, "maximize"), "goals_satisfied"),
        (reports_m_then_fails, M_GOAL, "campaign_idle"),  # a failed workflow does not count
    ],
)
def test_goal_met_by_workflow_metrics(block, goal, exit_reason) -> None:
    assert _run(_spec(Goals(goal), block)).exit_reason == exit_reason


def test_goal_met_by_restored_metric_range(tmp_path) -> None:
    write_checkpoint(
        checkpoint_path(str(tmp_path), "emb"),
        CampaignCheckpoint(campaign_name="emb", metric_range={"m": [5.0, 5.0]}),
    )
    spec = _spec(Goals(M_GOAL), no_metrics, launch_on_start=False, checkpoint_dir=str(tmp_path))
    assert _run(spec).exit_reason == "goals_satisfied"


async def reports_big_int_then_m(flow, reporter) -> None:
    """A value that cannot be a float comes first: it must not stop "m" being
    recorded, nor the rest of the completion handling."""
    await reporter.emit(score=0.0, metrics={"big": 10**400, "m": 5.0})


def test_unusable_metric_value_does_not_stop_the_rest() -> None:
    assert _run(_spec(Goals(M_GOAL), reports_big_int_then_m)).exit_reason == "goals_satisfied"


def test_goal_on_a_built_in_observation_key_is_unmet_not_fatal() -> None:
    # obs["running"] is a dict: comparing it to the threshold would raise
    # inside the policy cycle, which no caller catches.
    goal = Goal("g", metric="running", threshold=1.0, direction="maximize")
    assert _run(_spec(Goals(goal), reports_m)).exit_reason == "campaign_idle"


def test_malformed_checkpoint_metric_range_is_dropped(tmp_path) -> None:
    write_checkpoint(
        checkpoint_path(str(tmp_path), "emb"),
        CampaignCheckpoint(campaign_name="emb", metric_range={"m": "not-a-pair"}),
    )
    spec = _spec(Goals(M_GOAL), no_metrics, launch_on_start=False, checkpoint_dir=str(tmp_path))
    assert _run(spec).exit_reason == "campaign_idle"


def test_host_signal_handler_is_put_back_by_default() -> None:
    """With the default install_signal_handlers=True AuCaM takes SIGTERM over
    for the run, and gives the host's own handler back when the run ends."""

    def host() -> None:
        pass

    async def main():
        async with engine() as flow:
            cm = CampaignManager(flow)  # the default
            loop = asyncio.get_running_loop()
            loop.add_signal_handler(signal.SIGTERM, host)
            loop.call_later(0.5, cm.stop)
            out = await asyncio.wait_for(cm.run(_spec(CampaignController(), sleeper)), 20.0)
            # asyncio has no getter; read its bookkeeping to check whose handler it is.
            handlers = getattr(loop, "_signal_handlers", None)
            handle = handlers.get(signal.SIGTERM) if isinstance(handlers, dict) else None
            callback = getattr(handle, "_callback", None)
            return out, loop.remove_signal_handler(signal.SIGTERM), callback

    out, still_installed, callback = asyncio.run(main())
    assert out.exit_reason == "signal"
    assert still_installed
    assert callback is host


SIGNALS = (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)


@pytest.fixture(autouse=True)
def signals_not_blocked():
    """A process inherits its blocked signals from the shell that started it, and
    a blocked one is never delivered: these tests must not depend on that."""
    inherited = signal.pthread_sigmask(signal.SIG_UNBLOCK, SIGNALS)
    yield
    signal.pthread_sigmask(signal.SIG_SETMASK, inherited)


def _run_with_host_handlers(spec, host, **manager_kw):
    """Run with ``host(signum)`` handling the signals through signal.signal(),
    set after the engine was created (which installs handlers of its own).
    Returns the outcome and who handles the signals after the run."""

    async def main():
        async with engine() as flow:
            loop = asyncio.get_running_loop()
            for sig in SIGNALS:
                loop.remove_signal_handler(sig)
                signal.signal(sig, host)
            out = await CampaignManager(flow, **manager_kw).run(spec)
            return out, [signal.getsignal(sig) for sig in SIGNALS]

    previous = {sig: signal.getsignal(sig) for sig in SIGNALS}
    try:
        return asyncio.run(asyncio.wait_for(main(), timeout=30.0))
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@pytest.mark.parametrize("install", [True, False])
def test_process_signal_handlers_are_put_back(install) -> None:
    def host(signum, frame) -> None: ...

    spec = _spec(CampaignController(), no_metrics)
    out, after = _run_with_host_handlers(spec, host, install_signal_handlers=install)
    assert out.completed == {"w": 1}
    assert after == [host] * len(SIGNALS)


async def signals_then_finishes(flow, reporter) -> None:
    for sig in SIGNALS:
        os.kill(os.getpid(), sig)
        await asyncio.sleep(0.1)
    await reporter.emit(score=1.0)


def test_signal_during_a_run_reaches_the_host() -> None:
    """With install_signal_handlers=False the host decides what a signal means."""
    got: list[int] = []
    out, _ = _run_with_host_handlers(
        _spec(CampaignController(), signals_then_finishes),
        lambda signum, frame: got.append(signum),
        install_signal_handlers=False,
    )
    assert got == list(SIGNALS)
    assert out.completed == {"w": 1}


async def sends_sigterm(flow, reporter) -> None:
    os.kill(os.getpid(), signal.SIGTERM)
    await asyncio.sleep(30)


def test_sigterm_stops_the_campaign_by_default() -> None:
    got: list[int] = []

    def host(signum, frame) -> None:
        got.append(signum)

    out, after = _run_with_host_handlers(_spec(CampaignController(), sends_sigterm), host)
    assert out.exit_reason == "signal"
    assert got == []  # AuCaM had it for the run
    assert after == [host] * len(SIGNALS)


def test_a_signal_that_shuts_the_engine_down_ends_the_campaign() -> None:
    """A host that asks AuCaM to leave signals alone and sets no handler leaves
    them to the engine, which shuts down: the campaign must end, not relaunch
    workflows that are cancelled at once."""

    async def main():
        async with engine() as flow:
            cm = CampaignManager(flow, install_signal_handlers=False)
            return await cm.run(_spec(CampaignController(launch=["w"]), sends_sigterm))

    out = asyncio.run(asyncio.wait_for(main(), timeout=30.0))
    assert out.exit_reason == "engine_shutdown"


# ── what a goal reads: per-workflow best, source, workflow types, count ─────


async def reports_peak_then_drops(flow, reporter) -> None:
    """A peak a later report lost still counts: the final report says 0."""
    await reporter.emit(score=0.0, metrics={"m": 9.0})
    await asyncio.sleep(0.4)  # long enough for a policy cycle to read it
    await reporter.emit(score=0.0, metrics={"m": 0.0})


def test_goal_met_by_a_peak_the_final_report_lost() -> None:
    assert _run(_spec(Goals(M_GOAL), reports_peak_then_drops)).exit_reason == "goals_satisfied"


class GoalsWithObs(Goals):
    """Publishes its own value of "m", so the observation has one."""

    def __init__(self, goal: Goal, value: float) -> None:
        super().__init__(goal)
        self._value = value

    def observe(self, **kwargs) -> dict:
        obs = super().observe(**kwargs)
        obs["m"] = self._value
        return obs


def test_source_observation_ignores_what_workflows_recorded() -> None:
    # reports_m records m=5.0, which would satisfy the goal under "auto".
    goal = Goal("g", "m", 4.0, "maximize", source="observation")
    assert _run(_spec(Goals(goal), reports_m)).exit_reason == "campaign_idle"


def test_source_recorded_ignores_the_observation() -> None:
    goal = Goal("g", "m", 4.0, "maximize", source="recorded")
    spec = _spec(GoalsWithObs(goal, 0.0), reports_m)
    assert _run(spec).exit_reason == "goals_satisfied"


def test_source_auto_prefers_the_observation() -> None:
    # Same workflow and threshold as above, but "auto" reads the observation's
    # 0.0 rather than the recorded 5.0.
    goal = Goal("g", "m", 4.0, "maximize")
    spec = _spec(GoalsWithObs(goal, 0.0), reports_m)
    assert _run(spec).exit_reason == "campaign_idle"


def test_goal_counts_only_the_workflow_types_it_names() -> None:
    # The only workflow type here is "w".
    assert (
        _run(_spec(Goals(Goal("g", "m", 4.0, "maximize", workflows=("w",))), reports_m)).exit_reason
        == "goals_satisfied"
    )
    assert (
        _run(
            _spec(Goals(Goal("g", "m", 4.0, "maximize", workflows=("other",))), reports_m)
        ).exit_reason
        == "campaign_idle"
    )


N_GOAL = Goal("g", "m", 4.0, "maximize", count=2)


def test_n_of_n_goal_is_unmet_on_one_workflow() -> None:
    assert _run(_spec(Goals(N_GOAL), reports_m)).exit_reason == "campaign_idle"


def test_n_of_n_goal_is_met_by_restored_hits(tmp_path) -> None:
    write_checkpoint(
        checkpoint_path(str(tmp_path), "emb"),
        CampaignCheckpoint(campaign_name="emb", goal_hits={_goal_key(N_GOAL): 2}),
    )
    spec = _spec(Goals(N_GOAL), no_metrics, launch_on_start=False, checkpoint_dir=str(tmp_path))
    assert _run(spec).exit_reason == "goals_satisfied"
