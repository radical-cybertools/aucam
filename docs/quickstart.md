# Quick start

This campaign runs a toy simulation until ten of them have succeeded. It needs
no cluster.

```python
import asyncio
import random

from radical.asyncflow import WorkflowEngine
from rhapsody.backends.execution.concurrent import ConcurrentExecutionBackend

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    WorkflowConfig,
    WorkflowReporter,
)


async def my_sim(flow, reporter: WorkflowReporter) -> None:
    @flow.function_task
    async def step() -> float:
        await asyncio.sleep(0.05)
        return random.random()

    for i in range(5):
        await reporter.emit(score=await step(), iteration=i)


spec = CampaignSpec(
    name="my_campaign",
    budget=CampaignBudget(
        max_concurrent_workflows=4, max_concurrency_per_workflow=4, capacity={"cpus": 8}
    ),
    controller=CampaignController(launch=["sim"], goal_type="sim", goal_n=10),
    workflows=[
        WorkflowConfig(
            name="sim",
            workflow=my_sim,
            spending_limit={"cpu_hours": 0.01},  # most one workflow may spend, at first
            resources={"cpus": 1},  # what one workflow holds at once
        )
    ],
    policy_interval_s=0.5,
)


async def main() -> None:
    flow = await WorkflowEngine.create(backend=await ConcurrentExecutionBackend())
    try:
        outcome = await CampaignManager(flow).run(spec)
    finally:
        await flow.shutdown()
    print(outcome.exit_reason, outcome.completed, outcome.spent)


asyncio.run(main())
```

The controller keeps one `sim` request queued (`launch=`) and ends the campaign
after ten successful workflows (`goal_type`, `goal_n`). The log ends with a line
like this; `cancelled` counts the workflows still running when the goal was
reached:

```
[CM] Campaign my_campaign SUMMARY — exit=goals_satisfied run=13 ok=10 cancelled=3 ...
```

## Example campaigns

Each one has its own README. For what AuCaM adds to the last three, see
[Science campaigns](campaigns.md).

| Campaign | Shows |
|---|---|
| [`demo_campaign`](https://github.com/radical-cybertools/aucam/tree/devel/campaigns/demo_campaign) | Every AuCaM feature in one file; runs on a laptop in seconds |
| [`hpc_campaign`](https://github.com/radical-cybertools/aucam/tree/devel/campaigns/hpc_campaign) | The same on a cluster: YAML configuration, Dragon, telemetry, SLURM. Copy this one to start your own |
| [`ddsim_aucam`](https://github.com/radical-cybertools/aucam/tree/devel/campaigns/ddsim_aucam) | DeepDriveSim workflows |
| [`impeccable_campaign`](https://github.com/radical-cybertools/aucam/tree/devel/campaigns/impeccable_campaign) | Drug-discovery funnel with IMPECCABLE |
| [`impress_campaign`](https://github.com/radical-cybertools/aucam/tree/devel/campaigns/impress_campaign) | Protein design with IMPRESS |
| [`rose_campaign`](https://github.com/radical-cybertools/aucam/tree/devel/campaigns/rose_campaign) | Active learning with ROSE |
