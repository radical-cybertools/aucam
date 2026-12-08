"""CampaignManager(backend=[...]) and CampaignManager(flow=...): what the caller keeps.

The first backend is the default route; a task picks another with
``backend="<name>"``.  A Python workflow that declares ``flow`` gets that one
engine, so its tasks can use every route, and AuCaM leaves backends it was
given running when the campaign ends.

``flow=`` is the same idiom one level up (asteer item 175): a caller that is
already running something on an engine -- an inference service it owns for the
length of a job -- hands AuCaM that engine instead of a backend, and gets it
back still running.
"""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

from radical.asyncflow import LocalExecutionBackend

from src.aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    WorkflowConfig,
    WorkflowReporter,
)

ran_on: dict[str, str] = {}


async def _thread() -> str:
    return threading.current_thread().name


async def two_routes(reporter: WorkflowReporter, flow) -> None:
    default = flow.function_task(_thread)
    local = flow.function_task(_thread, backend="local")
    ran_on["default"] = await default()
    ran_on["local"] = await local()
    await reporter.emit(score=1.0)


async def one_route(reporter: WorkflowReporter, flow) -> None:
    """One route, because the borrowed-engine column declares one backend."""
    ran_on["borrowed"] = await flow.function_task(_thread)()
    await reporter.emit(score=1.0)


async def _backends():
    compute = await LocalExecutionBackend(
        ThreadPoolExecutor(max_workers=2, thread_name_prefix="compute"), name="compute"
    )
    local = await LocalExecutionBackend(
        ThreadPoolExecutor(max_workers=2, thread_name_prefix="local"), name="local"
    )
    return [compute, local]


def test_a_workflow_routes_tasks_to_named_backends_of_one_engine():
    async def main():
        backends = await _backends()
        out = await CampaignManager(backend=backends).run(
            CampaignSpec(
                name="routes",
                budget=CampaignBudget(
                    capacity={"cpus": 8},
                    max_concurrent_workflows=1,
                    max_concurrency_per_workflow=1,
                ),
                controller=CampaignController(
                    launch=["two_routes"], goal_type="two_routes", goal_n=1
                ),
                workflows=[
                    WorkflowConfig(
                        name="two_routes",
                        block=two_routes,
                        spending_limit={"cpu_hours": 1.0},
                        resources={"cpus": 1},
                    )
                ],
                policy_interval_s=0.05,
                shutdown_timeout_s=5.0,
            )
        )
        return out, backends

    out, backends = asyncio.run(asyncio.wait_for(main(), timeout=30.0))
    assert out.completed == {"two_routes": 1}, out
    assert ran_on["default"].startswith("compute"), "the first backend is the default route"
    assert ran_on["local"].startswith("local")
    # Backends the caller passed are the caller's: AuCaM does not shut them down.
    for b in backends:
        b.executor.submit(lambda: None).result(timeout=5)


def test_an_engine_the_caller_gave_is_still_running_afterwards():
    """ASTEER ITEM 175: the service and the campaign share one engine, and the service outlives
    the campaign.

    **It cannot be two engines**, which is why this idiom exists at all: a backend's task-state
    callback is a single slot (`rhapsody/backends/base.py:119` assigns `_callback_func`), so a
    second `WorkflowEngine` over the same backend would silently take AuCaM's task events --
    which is what its charging and telemetry read.

    **Mutation: shut the engine down when AuCaM did not build it, and the service loses its
    stream at the campaign's end** -- the same defect item 175 is about, wearing a different
    number.
    """
    from radical.asyncflow import WorkflowEngine

    async def main():
        backend = await LocalExecutionBackend(
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="borrowed"), name="borrowed")
        flow = await WorkflowEngine.create(backend=backend)
        out = await CampaignManager(backend=[backend], flow=flow).run(
            CampaignSpec(
                name="borrowed",
                budget=CampaignBudget(
                    capacity={"cpus": 8},
                    max_concurrent_workflows=1,
                    max_concurrency_per_workflow=1,
                ),
                controller=CampaignController(
                    launch=["two_routes"], goal_type="two_routes", goal_n=1
                ),
                workflows=[
                    WorkflowConfig(
                        name="two_routes",
                        block=one_route,
                        spending_limit={"cpu_hours": 1.0},
                        resources={"cpus": 1},
                    )
                ],
                policy_interval_s=0.05,
                shutdown_timeout_s=5.0,
            )
        )
        # The campaign is over; the engine is the caller's and must still take work.
        after = await flow.function_task(_thread)()
        await flow.shutdown(skip_execution_backend=True)
        return out, after

    out, after = asyncio.run(asyncio.wait_for(main(), timeout=30.0))
    assert out.completed == {"two_routes": 1}, out
    assert after, "the engine AuCaM was given did not survive the campaign"
