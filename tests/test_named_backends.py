"""Several named execution backends (AsyncFlow routes) through CampaignManager.

IMPRESS-A builds AuCaM's engine over `CampaignManager(backend=[compute, local])`
and sends its tasks to a route by name, so a list passed as `backend` must reach
AsyncFlow unchanged, every route must work inside a workflow, and AuCaM must
leave backends it was given running (the caller shuts them down).
"""

from __future__ import annotations

import asyncio

from rhapsody.backends.execution.concurrent import ConcurrentExecutionBackend

from src.aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    PolicyResult,
    WorkflowConfig,
    WorkflowReporter,
)

CAPACITY = {"cpus": 1024, "gpus": 64}  # the allocation tests run on


class Once(CampaignController):
    def __init__(self) -> None:
        super().__init__(launch=["routed"])
        self.results: list = []

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)

    def decide(self, obs: dict) -> PolicyResult:
        res = super().decide(obs)
        res.terminate = bool(self.results)
        return res


def test_a_list_of_backends_becomes_named_routes() -> None:
    seen: dict = {}

    async def routed(reporter: WorkflowReporter, flow=None) -> None:
        seen["routes"] = sorted(getattr(flow, "_backends", {}))

        @flow.function_task(backend="local")
        async def on_local() -> str:
            return "local"

        @flow.function_task  # no route: the first backend, "compute"
        async def on_default() -> str:
            return "default"

        seen["results"] = [await on_local(), await on_default()]
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.0})

    async def main():
        backends = [
            await ConcurrentExecutionBackend(name="compute"),
            await ConcurrentExecutionBackend(name="local"),
        ]
        ctl = Once()
        spec = CampaignSpec(
            name="routes",
            budget=CampaignBudget(
                capacity=CAPACITY, max_concurrent_workflows=1, max_concurrency_per_workflow=1
            ),
            controller=ctl,
            workflows=[
                WorkflowConfig(
                    name="routed",
                    block=routed,
                    spending_limit={"cpu_hours": 1000.0},
                    resources={"cpus": 1},
                )
            ],
            policy_interval_s=0.02,
            shutdown_timeout_s=5.0,
        )
        try:
            out = await asyncio.wait_for(CampaignManager(backend=backends).run(spec), 30.0)
            # Still usable after the campaign: AuCaM did not shut them down.
            states = [str(await b.state()) for b in backends]
        finally:
            for b in backends:
                await b.shutdown()
        return out, ctl, states

    out, ctl, states = asyncio.run(main())
    assert ctl.results and ctl.results[0].returncode == 0, out
    assert seen["routes"] == ["compute", "local"]
    assert seen["results"] == ["local", "default"]
    assert "SHUTDOWN" not in " ".join(states).upper(), states
