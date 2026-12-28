"""A campaign that was stopped continues after a restart, as after a crash."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from aucam import (
    Allocation,
    CampaignBudget,
    CampaignController,
    CampaignDecision,
    CampaignManager,
    CampaignSpec,
    LaunchPriority,
    LaunchRequest,
    PolicyResult,
    SchedulingPolicy,
    WorkflowConfig,
    checkpoint_path,
    read_checkpoint,
)

from .engine import engine, run_campaign


class Once(CampaignController):
    """Asks for ``n`` jobs in the first cycle, and never again."""

    def __init__(self, n: int = 5, cancel_first: bool = False, **request) -> None:
        super().__init__()
        self.n, self.cancel_first, self.request, self.sent = n, cancel_first, request, False

    def state(self):
        return {**super().state(), "sent": self.sent}

    def restore(self, state) -> None:
        super().restore(state)
        self.sent = state["sent"]

    def decide(self, obs: dict) -> PolicyResult:
        result = PolicyResult()
        if not self.sent:
            self.sent = True
            result.launch_requests = [
                LaunchRequest.make("job", context={"i": i}, **self.request) for i in range(self.n)
            ]
        elif self.cancel_first and obs["wf_types"]:
            result.decisions = {min(obs["wf_types"]): CampaignDecision.CANCEL}
        return result


def _spec(tmp_path: Path, work, controller, **kw) -> CampaignSpec:
    wf = {"cancel_grace_s": 0.0, **kw.pop("wf", {})}
    return CampaignSpec(
        name="c",
        budget=CampaignBudget(2, 2, spending={"cpu_hours": 100.0}),
        controller=controller,
        workflows=[
            WorkflowConfig(
                name="job",
                workflow=work,
                spending_limit={"cpu_hours": 2.0},
                launch_on_start=False,
                **wf,
            )
        ],
        checkpoint_dir=str(tmp_path),
        policy_interval_s=0.05,
        idle_exit_s=0.3,
        shutdown_timeout_s=5.0,
        **kw,
    )


async def _interrupt(spec: CampaignSpec, started: asyncio.Event, how: str = "stop"):
    async with engine() as flow:
        cm = CampaignManager(flow)
        task = asyncio.create_task(cm.run(spec))
        await asyncio.wait_for(started.wait(), 10)
        await asyncio.sleep(0.1)
        if how == "stop":
            cm.stop()
        else:
            await flow.shutdown()
        return await asyncio.wait_for(task, 20)


def _jobs(block_first_run: bool = True):
    """A job that hangs until ``open`` is set, and what ran."""
    ran: list[int] = []
    flags = {"open": not block_first_run}
    started = asyncio.Event()

    async def job(flow, reporter, context) -> None:
        ran.append(context["i"])
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.5})
        if len(ran) >= 2:
            started.set()
        if not flags["open"]:
            await asyncio.sleep(60)

    return job, ran, flags, started


@pytest.mark.parametrize(("how", "reason"), [("stop", "signal"), ("engine", "engine_shutdown")])
def test_queue_and_running_workflows_survive_a_stop(tmp_path: Path, how, reason) -> None:
    async def main():
        job, ran, flags, started = _jobs()
        first = await _interrupt(_spec(tmp_path, job, Once()), started, how)
        assert first.exit_reason == reason
        assert sorted(ran) == [0, 1]
        ckpt = read_checkpoint(checkpoint_path(str(tmp_path), "c"))
        assert len(ckpt.queue) == 3 and len(ckpt.active) == 2 and not ckpt.finished

        ran.clear()
        flags["open"] = True
        second = await asyncio.wait_for(run_campaign(_spec(tmp_path, job, Once())), 30)
        assert sorted(ran) == [0, 1, 2, 3, 4]
        assert second.completed == {"job": 5}
        # Two interrupted runs and five complete ones, each charged once.
        assert first.spent == pytest.approx({"cpu_hours": 1.0})
        assert second.spent == pytest.approx({"cpu_hours": 3.5})

    asyncio.run(main())


def test_a_run_the_controller_was_cancelling_is_not_started_again(tmp_path: Path) -> None:
    async def main():
        job, ran, _, started = _jobs()
        spec = _spec(tmp_path, job, Once(n=2, cancel_first=True), wf={"cancel_grace_s": 3.0})
        await _interrupt(spec, started)
        ckpt = read_checkpoint(checkpoint_path(str(tmp_path), "c"))
        assert len(ran) == 2
        assert ckpt.cancelled == 2 and len(ckpt.active) == 1

    asyncio.run(main())


def test_a_run_that_exits_in_its_grace_period_starts_again(tmp_path: Path) -> None:
    """It exits because it was asked to, so it is not done."""

    async def main():
        started = asyncio.Event()

        async def job(flow, reporter, context) -> None:
            started.set()
            while await reporter.poll() is None:
                await asyncio.sleep(0.02)

        await _interrupt(_spec(tmp_path, job, Once(n=1), wf={"cancel_grace_s": 3.0}), started)
        ckpt = read_checkpoint(checkpoint_path(str(tmp_path), "c"))
        assert [r.workflow_type for r in ckpt.active] == ["job"]

    asyncio.run(main())


def test_exact_and_priority_survive_a_restart(tmp_path: Path) -> None:
    async def main():
        job, _, flags, started = _jobs()
        request = {
            "priority": LaunchPriority.HIGH,
            "spending_limit": {"cpu_hours": 1.0},
            "exact": True,
        }
        await _interrupt(_spec(tmp_path, job, Once(**request)), started)
        seen = []

        class Watch(SchedulingPolicy):
            def size(self, request, ctx):
                seen.append((request.exact, request.priority))
                return super().size(request, ctx)

        flags["open"] = True
        spec = _spec(tmp_path, job, Once(**request), scheduling_policy=Watch())
        await asyncio.wait_for(run_campaign(spec), 30)
        assert len(seen) >= 5 and set(seen) == {(True, LaunchPriority.HIGH)}

    asyncio.run(main())


@pytest.mark.parametrize("limit", [{}, {"cpu_hours": 0.0}, {"llm_tokens": 10.0}])
def test_a_policy_cannot_leave_out_the_spending_limit(tmp_path: Path, limit) -> None:
    class NoLimit(SchedulingPolicy):
        def size(self, request, ctx):
            return Allocation(spending_limit=dict(limit))

    async def main():
        given = []

        async def job(flow, reporter, context) -> None:
            given.append(context["spending_limit"])
            await reporter.emit(metrics={"cpu_hours": 5.0})  # past its limit of 2
            await asyncio.sleep(30)

        spec = _spec(tmp_path, job, Once(n=1), scheduling_policy=NoLimit())
        outcome = await asyncio.wait_for(run_campaign(spec), 20)
        assert given[0]["cpu_hours"] == 2.0
        assert outcome.cancelled == {"job": 1} and outcome.budget_cancels == 1

    asyncio.run(main())
