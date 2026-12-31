# Migrating from 0.2.0

Eight changes in 0.3.0 can stop a campaign that ran on 0.2.0. This page is what
to do about each; the [changelog](changelog.md) has the full list, including the
changes that need nothing from you.

Work through the first three in order: they are the ones that stop a campaign
from starting at all.

## 1. `CampaignManager` takes the engine

You create the AsyncFlow engine and hand it over. AuCaM no longer makes one from
a `backend=` argument, and no longer shuts one down.

```python
# 0.2.0
cm = CampaignManager(backend=["dragon"])
outcome = await cm.run(spec)

# 0.3.0
flow = await WorkflowEngine.create(backend=["dragon"])
try:
    cm = CampaignManager(flow)
    outcome = await cm.run(spec)
finally:
    await flow.shutdown()  # yours to close, and it closes its backends
```

A signal handler of your own has to be installed **after** the engine is
created, or the engine's own handler replaces it.

## 2. A workflow is a block, and the parameter is `flow`

`WorkflowConfig.block` is now `workflow`, it is required, and the function must
accept a parameter named `flow`.

```python
# 0.2.0
WorkflowConfig(name="sim", block=run_sim, ...)

# 0.3.0
WorkflowConfig(name="sim", workflow=run_sim, ...)

async def run_sim(flow, reporter):   # `flow` by name, not by position
    ...
```

A workflow that does not accept `flow` is rejected when the spec is built, so
this one shows up immediately.

## 3. `launch_cmd`, `env` and `task_description` are gone

Run a program from a block instead, as a `@flow.executable_task`. See "Running a
program" in [Workflows](workflows.md).

The variables AuCaM used to set for the program are in `context["cm_env"]`.
The exception is `CM_CTX_<KEY>`: pass what the program needs from `context`
yourself.

## 4. A campaign waits for every goal

With both `goal_type` / `goal_n` and `Goal` objects from `goals()`, whichever was
reached first used to end the campaign, leaving the other unmet. Now the count is
one more goal: the built-in rules keep launching until it is reached **and**
every `Goal` is met.

- What is still outstanding is in `obs["goals_unmet"]`.
- A controller that returns `terminate=True` still ends the campaign at once, but
  with goals unmet that is now reported as `exit_reason="controller_terminate"`
  rather than `"goals_satisfied"`.

If you relied on the first goal ending the campaign, declare only that goal.

## 5. A request's spending limit is a floor, not the figure

`LaunchRequest.spending_limit` is the controller's intent. Learning may raise it
when the type turns out to cost more, but never lower it: lowering a cap cancels
work that was meant to be allowed.

It used to be used exactly as given, which switched learning off for a type for
as long as the controller kept setting one. For the old behaviour, set
`LaunchRequest.exact=True` on that request. `resources` are unchanged.

## 6. Over-use cancellation is gone

AuCaM no longer cancels a workflow for using more CPUs or GPUs at once than it
was given. Dragon places tasks with a real view of its nodes and will not
oversubscribe them, and the concurrent backend runs on a pool sized from the
machine — so this was a coarser check in front of a scheduler that knows more,
and it killed real scientific work on the strength of a number the campaign
author had guessed.

Removed with it: `WorkflowResult.over_resources`,
`CampaignOutcome.resource_cancels`, and the `resource_cancels` property. Drop any
reference to them.

The budget still cancels a workflow that spends past its own limit.

## 7. `CampaignBudget.capacity` raises `TypeError`

Drop the argument. The backend decides what its nodes can hold;
`max_concurrent_workflows` and `max_waiting_tasks` bound what AuCaM has in
flight. Per-type `resources` are untouched.

## 8. `target_utilization` and `overcommit` raise `TypeError`

Drop them. Both inferred free capacity from a utilization average across nodes,
which the backend measures directly. Node utilization is still collected and
still reaches the controller in `obs["load"]["utilization"]` — only the gating is
gone.

`SizingContext.raised_resources` is gone too. Only over-use cancellation ever
wrote to it, so it was a dead input to every scheduling policy.

## Checkpoints

A checkpoint written by 0.2.0 still loads. Fields this version does not know are
dropped with a warning, so a campaign interrupted under 0.2.0 can be resumed
under 0.3.0.

## If something else broke

The [changelog](changelog.md) lists every change, not only the breaking ones.
The most likely candidates for a surprise, none of which needs a code change:

- **Priorities are followed by every policy.** `HIGH` starts before `NORMAL`,
  whatever the type. Nothing changes for a campaign that sets no priorities.
- **The scheduling policy learns from every finished workflow**, including ones
  launched by a dependency or at the start of the campaign. A bandit will reach
  different conclusions than it did on 0.2.0.
- **A campaign ends when its goal can no longer be reached** — a goal on a type
  that was set aside, or that nothing can unlock, now ends the campaign with
  `exit_reason="goal_type_quarantined"` instead of running to the budget.
