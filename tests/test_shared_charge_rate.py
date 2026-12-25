"""The rate a workflow is told is the rate AuCaM charges it."""
import asyncio
from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    PolicyResult,
    WorkflowConfig,
)
from tests.engine import run_campaign


def _spec(seen, **wf):
    async def block(flow, context):
        seen.update(context)
        return {"score": 1.0}
    class Stop(CampaignController):
        def decide(self, obs):
            done = obs.get("completed") or obs.get("results") or []
            return PolicyResult(stop=bool(done))

    return CampaignSpec(
        name="rate",
        controller=Stop(),
        budget=CampaignBudget(max_concurrent_workflows=1, max_concurrency_per_workflow=1, spending={"cpu_hours": 100.0}),
        workflows=[WorkflowConfig(name="w", workflow=block, launch_on_start=True, spending_limit={"cpu_hours": 10.0}, **wf)],
        policy_interval_s=0.05, shutdown_timeout_s=5.0,
    )


def _run(**wf):
    seen = {}
    asyncio.run(asyncio.wait_for(run_campaign(_spec(seen, **wf)), timeout=30.0))
    return seen


def test_rate_derived_from_resources_is_shared():
    ctx = _run(resources={"cpus": 4})
    assert ctx["resources"] == {"cpus": 4}
    assert ctx["cost_rate"] == {"cpu_hours": 4.0}


def test_a_declared_rate_overrides_and_resources_still_travel():
    ctx = _run(resources={"cpus": 4}, cost_rate={"cpu_hours": 10.0})
    assert ctx["resources"] == {"cpus": 4}          # what it may use
    assert ctx["cost_rate"] == {"cpu_hours": 10.0}  # what it is charged
