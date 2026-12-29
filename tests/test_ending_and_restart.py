"""How a campaign ends, and what the next one starts with."""

from __future__ import annotations

import asyncio
import logging

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignDecision,
    CampaignManager,
    CampaignSpec,
    LaunchRequest,
    LaunchRule,
    PolicyResult,
    RankingSchedulingPolicy,
    WorkflowConfig,
    WorkflowDependency,
    checkpoint_path,
    read_checkpoint,
)

from .engine import engine, run_campaign


def _type(name: str, workflow, **kw) -> WorkflowConfig:
    kw = {"launch_on_start": False, "resources": {"cpus": 1}, **kw}
    return WorkflowConfig(name=name, workflow=workflow, spending_limit={"cpu_hours": 1.0}, **kw)


def _spec(controller, workflows, **kw) -> CampaignSpec:
    kw = {"policy_interval_s": 0.05, "idle_exit_s": 0.3, "shutdown_timeout_s": 5.0, **kw}
    return CampaignSpec(
        name="c",
        budget=CampaignBudget(4, 4, spending={"cpu_hours": 100.0}),
        controller=controller,
        workflows=workflows,
        **kw,
    )


# ── A signal while the campaign is ending ────────────────────────────────────


async def _run_and_signal(spec: CampaignSpec, ending: asyncio.Event, times: int):
    async with engine() as flow:
        cm = CampaignManager(flow)
        task = asyncio.create_task(cm.run(spec))
        await asyncio.wait_for(ending.wait(), 10)
        for _ in range(times):
            cm.stop()
            await asyncio.sleep(0.1)
        return await asyncio.wait_for(task, 15)


def _slow_to_stop(ending: asyncio.Event, saved: list[str]):
    """A workflow that needs half a second of its grace period to save its work."""

    async def slow(flow, reporter) -> None:
        await reporter.emit(score=1.0, metrics={})
        while await reporter.poll() is None:
            await asyncio.sleep(0.02)
        ending.set()
        await asyncio.sleep(0.5)
        saved.append("slow")

    return slow


@pytest.mark.parametrize("times", [1, 3])
def test_a_signal_while_ending_leaves_a_finished_campaign_finished(tmp_path, times) -> None:
    saved: list[str] = []

    async def quick(flow) -> None:
        await asyncio.sleep(0.3)

    async def main():
        ending = asyncio.Event()
        spec = _spec(
            CampaignController(goal_type="quick", goal_n=1),
            [
                _type("quick", quick, launch_on_start=True),
                _type(
                    "slow", _slow_to_stop(ending, saved), launch_on_start=True, cancel_grace_s=4.0
                ),
            ],
            checkpoint_dir=str(tmp_path),
        )
        return await _run_and_signal(spec, ending, times)

    out = asyncio.run(main())
    ckpt = read_checkpoint(checkpoint_path(tmp_path, "c"))

    assert out.exit_reason == "goals_satisfied"
    assert saved == ["slow"]  # it had its grace period
    assert ckpt.finished and ckpt.exit_reason == "goals_satisfied"


def test_a_second_signal_does_not_skip_the_final_checkpoint(tmp_path) -> None:
    saved: list[str] = []

    async def main():
        ending, started = asyncio.Event(), asyncio.Event()
        slow = _slow_to_stop(ending, saved)

        async def job(flow, reporter) -> None:
            started.set()
            await slow(flow, reporter)

        spec = _spec(
            CampaignController(),
            [_type("slow", job, launch_on_start=True, cancel_grace_s=4.0)],
            checkpoint_dir=str(tmp_path),
        )
        async with engine() as flow:
            cm = CampaignManager(flow)
            task = asyncio.create_task(cm.run(spec))
            await asyncio.wait_for(started.wait(), 10)
            await asyncio.sleep(0.2)
            cm.stop()
            await asyncio.wait_for(ending.wait(), 10)
            cm.stop()
            return await asyncio.wait_for(task, 15)

    out = asyncio.run(main())

    assert out.exit_reason == "signal"
    assert saved == ["slow"]
    assert not read_checkpoint(checkpoint_path(tmp_path, "c")).finished


def test_cancelling_run_while_it_ends_still_cancels_it(tmp_path) -> None:
    """A host that cancels run() gets its CancelledError, and the checkpoint."""

    async def main():
        ending = asyncio.Event()

        async def quick(flow) -> None:
            await asyncio.sleep(0.3)

        spec = _spec(
            CampaignController(goal_type="quick", goal_n=1),
            [
                _type("quick", quick, launch_on_start=True),
                _type("slow", _slow_to_stop(ending, []), launch_on_start=True, cancel_grace_s=4.0),
            ],
            checkpoint_dir=str(tmp_path),
        )
        async with engine() as flow:
            task = asyncio.create_task(CampaignManager(flow).run(spec))
            await asyncio.wait_for(ending.wait(), 10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 15)

    asyncio.run(main())
    assert read_checkpoint(checkpoint_path(tmp_path, "c")).finished


# ── Requests held by a dependency ────────────────────────────────────────────


@pytest.mark.parametrize("own_observe", [False, True])
@pytest.mark.parametrize("how", [{"launch": ["after"]}, {"rules": [LaunchRule("after")]}])
def test_a_launch_rule_asks_once_for_a_type_that_waits(how, own_observe) -> None:
    ran: list[str] = []
    held: list[int] = []

    class Ctrl(CampaignController):
        if own_observe:

            def observe(self, queue_snapshot, budget, running=None, **kw) -> dict:
                return {"queue_snapshot": queue_snapshot, "budget": budget}

        def decide(self, obs) -> PolicyResult:
            held.append(obs.get("held_requests", {}).get("after", 0))
            result = super().decide(obs)
            if ran:  # the dependency is met: what follows is another matter
                result.launch_requests = []
            return result

    async def first(flow) -> None:
        await asyncio.sleep(0.6)  # about 12 policy cycles
        ran.append("first")

    async def after(flow) -> None:
        ran.append("after")

    spec = _spec(
        Ctrl(**how),
        [_type("first", first, launch_on_start=True), _type("after", after)],
        dependencies=[WorkflowDependency(source="first", target="after")],
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), 15))

    assert ran == ["first", "after"]
    assert max(held) == 1


def test_a_request_that_can_never_start_does_not_keep_the_campaign_open(caplog) -> None:
    async def first(flow) -> None:
        pass

    async def after(flow) -> None:
        raise AssertionError("its dependency was never met")

    spec = _spec(
        CampaignController(launch=["after"]),
        [_type("first", first, launch_on_start=True), _type("after", after)],
        dependencies=[
            WorkflowDependency(source="first", target="after", condition=lambda r: False)
        ],
    )
    with caplog.at_level(logging.WARNING, logger="aucam"):
        out = asyncio.run(asyncio.wait_for(run_campaign(spec), 8))

    assert out.exit_reason == "campaign_idle"
    assert "1 request(s) for 'after' never ran: no 'first' run passed" in caplog.text


# ── What a new or restarted campaign starts with ─────────────────────────────


class _RanksOnce(RankingSchedulingPolicy):
    """Ranks in the first campaign; its model is down in the second."""

    down = False

    async def refresh(self, ctx, queued, obs) -> None:
        if self.down:
            raise ConnectionError("no model")
        self.set_ranking(["b", "a"], {"b": 5.0}, ctx.policy_cycles)


def test_a_reused_ranking_policy_starts_without_the_old_ranking() -> None:
    policy = _RanksOnce(max_age_cycles=1000)
    order: list[str] = []

    def spec() -> CampaignSpec:
        async def a(flow) -> None:
            order.append("a")
            await asyncio.sleep(0.2)

        async def b(flow) -> None:
            order.append("b")
            await asyncio.sleep(0.2)

        return _spec(
            CampaignController(),
            [_type("a", a, launch_on_start=True), _type("b", b, launch_on_start=True)],
            scheduling_policy=policy,
        )

    asyncio.run(asyncio.wait_for(run_campaign(spec()), 15))
    assert policy.ranking == ["b", "a"]

    policy.down = True
    asyncio.run(asyncio.wait_for(run_campaign(spec()), 15))
    assert policy.ranking is None and policy.factors == {}
    assert not policy.fresh()


def test_a_ranking_set_before_the_first_campaign_is_used() -> None:
    policy = RankingSchedulingPolicy(max_age_cycles=1000)
    policy.set_ranking(["a"], None, 0)

    async def a(flow) -> None:
        pass

    spec = _spec(
        CampaignController(), [_type("a", a, launch_on_start=True)], scheduling_policy=policy
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), 15))
    assert policy.ranking == ["a"]


class _FinishOne(CampaignController):
    """Asks for one job per run of the campaign, and ends it with FINISH."""

    asked = False

    def decide(self, obs) -> PolicyResult:
        result = PolicyResult(
            decisions={wf_id: CampaignDecision.FINISH for wf_id in obs["live_reports"]}
        )
        if not self.asked:
            self.asked = True
            result.launch_requests = [LaunchRequest.make("job")]
        return result


def test_the_finished_count_survives_a_restart(tmp_path) -> None:
    async def job(flow, reporter) -> None:
        await reporter.emit(score=1.0, metrics={})
        while await reporter.poll() is None:
            await asyncio.sleep(0.02)

    async def once(stop: bool):
        ctrl = _FinishOne()
        spec = _spec(
            ctrl,
            [_type("job", job, cancel_grace_s=2.0)],
            checkpoint_dir=str(tmp_path),
            idle_exit_s=2.0 if stop else 0.3,
        )
        async with engine() as flow:
            cm = CampaignManager(flow)
            task = asyncio.create_task(cm.run(spec))
            if stop:
                while not ctrl.finished:
                    await asyncio.sleep(0.02)
                cm.stop()
            return await asyncio.wait_for(task, 15)

    first = asyncio.run(once(stop=True))
    second = asyncio.run(once(stop=False))

    assert (first.exit_reason, first.finished) == ("signal", {"job": 1})
    assert second.completed == {"job": 2}
    assert second.finished == {"job": 2}
