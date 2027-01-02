"""The engine AuCaM is given: its named backends, whose it is, and what is checked.

A workflow type that routes tasks with ``@flow.function_task(backend=...)``
names those backends in ``WorkflowConfig.backends``; a campaign whose engine
lacks one must not start.
"""

from __future__ import annotations

import ast
import asyncio
import gc
from pathlib import Path

import pytest
from radical.asyncflow import WorkflowEngine
from rhapsody.backends.execution.concurrent import ConcurrentExecutionBackend

import aucam
from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    WorkflowConfig,
)
from tests.engine import engine


def _spec(*workflows: WorkflowConfig, name: str = "routes") -> CampaignSpec:
    return CampaignSpec(
        name=name,
        budget=CampaignBudget(max_concurrent_workflows=2, max_concurrency_per_workflow=2),
        controller=CampaignController(goal_type=workflows[0].name, goal_n=1),
        workflows=list(workflows),
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
    )


def _wf(name: str, block, **kw) -> WorkflowConfig:
    return WorkflowConfig(
        name=name, workflow=block, spending_limit={"cpu_hours": 1.0}, resources={"cpus": 1}, **kw
    )


def _on_engine(fn, *backends: str):
    async def main():
        async with engine(*backends) as flow:
            return await asyncio.wait_for(fn(flow), 30.0)

    return asyncio.run(main())


def test_tasks_reach_the_backends_they_name() -> None:
    seen: list = []

    async def routed(flow) -> None:
        @flow.function_task(backend="local")
        async def on_local() -> str:
            return "local"

        @flow.function_task  # no route: the first backend, "compute"
        async def on_default() -> str:
            return "default"

        seen.extend([await on_local(), await on_default()])

    async def run(flow):
        out = await CampaignManager(flow).run(_spec(_wf("routed", routed, backends=["local"])))

        @flow.function_task
        async def later() -> str:
            return "still running"

        # The engine is the caller's: a campaign leaves it running.
        return out, await later()

    out, after = _on_engine(run, "compute", "local")
    assert out.completed == {"routed": 1}
    assert seen == ["local", "default"]
    assert after == "still running"


def test_a_missing_backend_stops_the_campaign_before_it_starts() -> None:
    started: list = []

    async def block(flow) -> None:
        started.append(1)

    spec = _spec(
        _wf("plain", block),
        _wf("train", block, backends=["concurrent", "dragon"]),
        _wf("ai", block, backends=["vllm"]),
    )

    async def run(flow):
        with pytest.raises(ValueError) as err:
            await CampaignManager(flow).run(spec)
        return str(err.value)

    message = _on_engine(run, "concurrent", "local")
    # Every problem at once, with what the engine does have.
    assert "'train'" in message and "'dragon'" in message
    assert "'ai'" in message and "'vllm'" in message
    assert "'concurrent', 'local'" in message
    assert "'plain'" not in message
    assert started == []


def test_an_undeclared_missing_backend_fails_the_workflow_and_says_so() -> None:
    async def block(flow) -> None:
        @flow.function_task(backend="dragon")
        async def step(): ...

        await step()

    spec = _spec(_wf("w", block))
    spec.max_consecutive_failures = 1
    out = _on_engine(lambda flow: CampaignManager(flow).run(spec))
    assert out.exit_reason == "consecutive_failures"
    assert "Unknown backend 'dragon'" in out.failure_examples["w"]


def test_a_block_decorated_with_flow_block_works() -> None:
    seen: list = []

    async def run(flow):
        @flow.function_task
        async def step() -> int:
            return 7

        @flow.block
        async def sim(flow, reporter, context) -> None:
            seen.append((await step(), context["workflow_id"]))
            await reporter.emit(score=1.0)

        return await CampaignManager(flow).run(_spec(_wf("sim", sim)))

    out = _on_engine(run)
    assert out.completed == {"sim": 1}
    assert seen[0][0] == 7 and seen[0][1].startswith("routes.sim.")


def test_cancelling_a_decorated_block_stops_its_tasks() -> None:
    ended: list = []

    async def run(flow):
        @flow.executable_task
        async def long():
            return "sleep 30"

        @flow.block
        async def sim(flow, reporter) -> None:
            try:
                await long()
            finally:
                ended.append(1)

        cm = CampaignManager(flow)
        asyncio.get_running_loop().call_later(0.5, cm.stop)
        return await cm.run(_spec(_wf("sim", sim)))

    out = _on_engine(run)
    assert out.exit_reason == "signal" and out.cancelled == {"sim": 1}
    assert ended == [1]


def test_only_an_engine_is_accepted() -> None:
    """The refusal names what the object is missing, not a package.

    AuCaM imports no engine: anything that can register a unit of work and
    declare a task on a backend will do, so the check is on those two and the
    message says which one is absent.
    """
    for bad in (None, object(), [object()]):
        with pytest.raises(TypeError, match="block and function_task"):
            CampaignManager(bad)

    class OnlyBlock:
        def block(self, fn):
            return fn

    with pytest.raises(TypeError, match="no function_task"):
        CampaignManager(OnlyBlock())


async def _noop(flow) -> None: ...


def test_a_shut_down_engine_is_refused() -> None:
    async def main():
        flow = await WorkflowEngine.create(backend=await ConcurrentExecutionBackend())
        await flow.shutdown()
        with pytest.raises(RuntimeError, match="shut down"):
            await CampaignManager(flow).run(_spec(_wf("w", _noop)))

    asyncio.run(main())


def test_an_engine_of_another_event_loop_is_refused() -> None:
    other = asyncio.new_event_loop()
    try:

        async def make():
            return await WorkflowEngine.create(backend=await ConcurrentExecutionBackend())

        flow = other.run_until_complete(make())

        async def main():
            with pytest.raises(RuntimeError, match="another event loop"):
                await CampaignManager(flow).run(_spec(_wf("w", _noop)))

        asyncio.run(main())
        other.run_until_complete(flow.shutdown())
    finally:
        other.close()


def test_one_engine_runs_several_campaigns_with_telemetry(tmp_path) -> None:
    pytest.importorskip("opentelemetry.sdk")  # aucam[telemetry]

    async def run(flow):
        cm = CampaignManager(flow, enable_telemetry=True, telemetry_checkpoint_dir=str(tmp_path))
        return [await cm.run(_spec(_wf("w", _noop), name=n)) for n in ("one", "two")]

    outs = _on_engine(run)
    assert [o.completed for o in outs] == [{"w": 1}, {"w": 1}]


def test_a_finished_campaign_is_not_kept_by_the_engines_telemetry() -> None:
    pytest.importorskip("opentelemetry.sdk")
    from aucam.campaign import _CampaignInstance  # noqa: PLC0415

    async def run(flow):
        telemetry = await flow.start_telemetry()
        for n in range(3):
            await CampaignManager(flow).run(_spec(_wf("w", _noop), name=f"c{n}"))
        await asyncio.sleep(0)
        gc.collect()
        kept = [o for o in gc.get_objects() if type(o) is _CampaignInstance]
        names = sorted(k.name for k in kept)
        await telemetry.stop()
        return names

    gc.collect()
    assert _on_engine(run) == []


def test_telemetry_that_does_not_start_does_not_stop_the_campaign(monkeypatch, caplog) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from rhapsody.telemetry.manager import TelemetryManager  # noqa: PLC0415

    async def broken(self) -> None:
        raise OSError("no space left on device")

    async def run(flow):
        manager = CampaignManager(flow, enable_telemetry=True)
        with monkeypatch.context() as m:
            m.setattr(TelemetryManager, "start", broken)
            first = await manager.run(_spec(_wf("w", _noop), name="one"))
        left = flow.telemetry  # what the next run would take for the user's own
        return first, left, await manager.run(_spec(_wf("w", _noop), name="two"))

    first, left, second = _on_engine(run)
    assert first.completed == second.completed == {"w": 1}
    assert left is None
    assert "no space left on device" in caplog.text


def test_aucam_itself_never_creates_or_shuts_down_an_engine() -> None:
    """The caller owns the engine: the package imports neither the engine nor an
    execution backend, and calls neither create() nor shutdown() on anything."""
    package = Path(aucam.__file__).parent
    found = []
    for path in sorted(package.glob("**/*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Call):
                attr = getattr(node.func, "attr", None)
                if attr in ("create", "shutdown"):
                    names = [f"{attr}()"]
            found += [
                f"{path.name}:{node.lineno}: {n}"
                for n in names
                if n.endswith("()")
                or n.startswith(("radical.asyncflow", "rhapsody.backends.execution"))
            ]
    assert found == []


@pytest.mark.parametrize("waits", [False, True])
def test_max_start_wait_s_ends_only_a_workflow_whose_task_has_not_started(waits) -> None:
    """The block starts at once either way; it is its task that may wait."""
    pytest.importorskip("opentelemetry.sdk")  # aucam[telemetry]

    async def run(flow):
        @flow.function_task
        async def work(*after) -> None:
            await asyncio.sleep(1.0)

        first = [work()] if waits else []

        async def block(flow) -> None:
            await work(*first)  # with first: waits for it, 1 s, before it starts

        spec = _spec(_wf("w", block, max_start_wait_s=0.4))
        return await CampaignManager(flow, enable_telemetry=True).run(spec)

    out = _on_engine(run)
    assert (out.cancelled if waits else out.completed) == {"w": 1}
