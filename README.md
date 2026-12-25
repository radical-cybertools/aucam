# AuCaM — Autonomous Campaign Manager

[![Tests](https://github.com/radical-cybertools/aucam/actions/workflows/tests.yml/badge.svg)](https://github.com/radical-cybertools/aucam/actions/workflows/tests.yml)
[![Docs](https://img.shields.io/badge/docs-latest-brightgreen.svg)](https://radical-cybertools.github.io/aucam/)
[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://pypi.org/project/aucam/)
[![PyPI Version](https://img.shields.io/pypi/v/aucam.svg)](https://pypi.org/project/aucam/)
[![License](https://img.shields.io/pypi/l/aucam.svg)](https://github.com/radical-cybertools/aucam/blob/main/LICENSE)

**AuCaM** runs scientific campaigns on HPC and in self-driving labs: one goal,
one budget, every decision made from live results.

A campaign is many runs at once, sharing one allocation toward one goal. AuCaM
decides which run starts next and how much it gets, ends runs that are good
enough, cancels runs that will not be, and stops when the goal or the budget is
reached. A run can be anything that reports a score: a simulation, an active
learner, an agentic design pipeline or a robotic experiment.

- **Resources where they are needed most** — the allocation is directed run
  after run, instead of a split fixed at the start.
- **Steering from live results** — by simple rules, your own code, an ADR policy
  or a language model.
- **One budget** — node-hours, GPU-hours, robot time or tokens, counted against
  one campaign limit.
- **Goal in, outcome out** — get back what was found and what it cost, ready to
  plan the next campaign.

![AuCaM as the middle layer of the agent stack](https://raw.githubusercontent.com/radical-cybertools/aucam/main/docs/figures/aucam-agents-schematic.png)

## Installation

```bash
pip install aucam    # Python 3.11 or newer
```

## Basic usage

```python
import asyncio
import random

from radical.asyncflow import WorkflowEngine
from rhapsody.backends.execution.concurrent import ConcurrentExecutionBackend

from aucam import CampaignBudget, CampaignController, CampaignManager, CampaignSpec, WorkflowConfig


async def my_sim(flow, reporter) -> None:
    @flow.function_task
    async def step() -> float:
        await asyncio.sleep(0.05)
        return random.random()

    for i in range(5):
        await reporter.emit(score=await step(), iteration=i)


spec = CampaignSpec(
    name="my_campaign",
    budget=CampaignBudget(
        max_concurrent_workflows=4, max_concurrency_per_workflow=4
    ),
    controller=CampaignController(launch=["sim"], goal_type="sim", goal_n=10),
    workflows=[
        WorkflowConfig(
            name="sim",
            workflow=my_sim,
            spending_limit={"cpu_hours": 0.01},
            cost_rate={"cpu_hours": 1.0},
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

## Documentation

- [Documentation and API reference](https://radical-cybertools.github.io/aucam/)
- [Example campaigns](https://github.com/radical-cybertools/aucam/tree/devel/campaigns),
  from a laptop demo to SLURM runs
- [Contributing](https://github.com/radical-cybertools/aucam/blob/devel/CONTRIBUTING.md)
  and [issues](https://github.com/radical-cybertools/aucam/issues)

## License

AuCaM is released under the
[MIT License](https://github.com/radical-cybertools/aucam/blob/main/LICENSE).
