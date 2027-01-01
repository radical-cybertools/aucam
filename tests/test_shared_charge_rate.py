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
        budget=CampaignBudget(
            max_concurrent_workflows=1,
            max_concurrency_per_workflow=1,
            spending={"cpu_hours": 100.0},
        ),
        workflows=[
            WorkflowConfig(
                name="w",
                workflow=block,
                launch_on_start=True,
                spending_limit={"cpu_hours": 10.0},
                **wf,
            )
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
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
    assert ctx["resources"] == {"cpus": 4}  # what it may use
    assert ctx["cost_rate"] == {"cpu_hours": 10.0}  # what it is charged


def test_gpu_utilization_follows_the_effective_rate():
    """A type that says resources={"gpus": N} is a GPU campaign, the same as
    one that declares cost_rate={"gpu_hours": N}."""
    from aucam.campaign import _CampaignInstance

    async def block(flow):
        return {"score": 1.0}

    def uses_gpus(**wf):
        spec = CampaignSpec(
            name="g",
            controller=_Noop(),
            budget=CampaignBudget(
                max_concurrent_workflows=1,
                max_concurrency_per_workflow=1,
                spending={"gpu_hours": 10.0},
            ),
            workflows=[
                WorkflowConfig(name="w", workflow=block, spending_limit={"gpu_hours": 1.0}, **wf)
            ],
        )
        cm = _CampaignInstance.__new__(_CampaignInstance)
        cm._workflows = {w.name: w for w in spec.workflows}
        return _CampaignInstance._campaign_uses_gpus.fget(cm)

    assert uses_gpus(resources={"cpus": 4, "gpus": 2}) is True
    assert uses_gpus(cost_rate={"gpu_hours": 2.0}) is True
    assert uses_gpus(resources={"cpus": 4}) is False


class _Noop(CampaignController):
    def decide(self, obs):
        return PolicyResult(stop=True)
