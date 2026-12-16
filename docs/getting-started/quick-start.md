# Quick start

This campaign runs on a laptop and takes a few seconds. It runs simulations
until five have completed, and stops those that do badly.

Save it as `quickstart.py`:

```python
import asyncio
import random

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    CancelRule,
    WorkflowConfig,
    WorkflowReport,
    WorkflowReporter,
)


async def simulation(reporter: WorkflowReporter) -> None:
    """Stands in for real work: the score drifts up or down with each step."""
    score, trend = 0.5, random.uniform(-0.1, 0.1)
    for step in range(10):
        await asyncio.sleep(0.2)
        score += trend
        await reporter.emit(score=score, iteration=step)


def score_too_low(report: WorkflowReport) -> bool:
    return report.score is not None and report.score < 0.3


spec = CampaignSpec(
    name="quickstart",
    budget=CampaignBudget(
        max_concurrent_workflows=4,
        max_concurrency_per_workflow=4,
        capacity={"cpus": 4},
        spending={"cpu_hours": 0.1},
    ),
    controller=CampaignController(
        launch=["simulation"],
        rules=[CancelRule("simulation", when=score_too_low)],
        goal_type="simulation",
        goal_n=5,
    ),
    workflows=[
        WorkflowConfig(
            name="simulation",
            block=simulation,
            spending_limit={"cpu_hours": 0.01},
            resources={"cpus": 1},
        )
    ],
    policy_interval_s=0.2,
)


async def main() -> None:
    outcome = await CampaignManager().run(spec)
    print("ended because:", outcome.exit_reason)
    print("completed:    ", outcome.completed)
    print("cancelled:    ", outcome.cancelled)
    print("spent:        ", outcome.spent)


if __name__ == "__main__":
    asyncio.run(main())
```

Run it:

```bash
python quickstart.py
```

The output looks like this, with numbers that differ from run to run:

```
ended because: goals_satisfied
completed:     {'simulation': 5}
cancelled:     {'simulation': 4}
spent:         {'cpu_hours': 0.004361971997047173}
```

`cancelled` also counts the simulations that were still running when the goal
was reached.

## What each part does

- **The workflow** is an `async` function. AuCaM passes it a `reporter`, and the
  function reports a score after each step.
- **The budget** allows four workflows at a time and 0.1 CPU-hours in total.
- **The controller** keeps one `simulation` request queued, cancels any
  simulation whose score falls below 0.3, and ends the campaign after five
  completed ones.
- **The outcome** says why the campaign ended, how many workflows completed or
  were cancelled, and what they spent.

## Next steps

- [Demo campaign](../demo-campaign-guide.md): dependencies, scheduling policies
  and learned allocations
- [Campaign developer guide](../campaign-developer-guide.md): command-line
  workflows, controllers, goals and limits
- [Budgets and spending](../budget.md): how AuCaM measures and limits cost
