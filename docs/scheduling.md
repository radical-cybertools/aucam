# Scheduling

When a slot frees up, the scheduling policy chooses which queued request starts
and how much it gets. CRITICAL requests always go first, and NORMAL requests
that wait longer than `age_threshold_s` become HIGH.

| Policy | Behaviour |
|---|---|
| `BanditSchedulingPolicy` (default) | Learns which workflow types succeed and favours them |
| `FIFOSchedulingPolicy` | Queue order |
| `LLMSchedulingPolicy`, `ADRSchedulingPolicy` | A language model or an ADR policy ranks the types |

Pass one as `CampaignSpec.scheduling_policy`. To keep what it learned:

- **for the next campaign in the same script**, pass the same policy object again:

    ```python
    policy = BanditSchedulingPolicy()
    await cm.run(CampaignSpec(..., scheduling_policy=policy))
    await cm.run(CampaignSpec(..., scheduling_policy=policy))  # starts with what it learned
    ```

- **for a later run of the script**, set `checkpoint_dir` and
  `learn_from_last_run=True`. This also keeps the learned cost of each type. See
  [Checkpoint and restart](running.md#checkpoint-and-restart).

## The bandit

The default is a UCB1 bandit over workflow types. It balances trying types it
knows little about with launching those that do best, and explores less as the
budget runs down. A completed workflow earns a reward of 1, any other 0.

- `reward_fn=` changes the reward, for example to the final score.
- `cost_aware=True` lowers the reward of types that cost more than average, so
  among types that succeed equally often the cheaper one is preferred.

![Bandit and budget](figures/aucam_bandit_budget.png)

## How much each workflow gets

When a workflow starts, it gets:

- a **spending limit** — how much it may spend in total: CPU-hours, GPU-hours,
  LLM tokens, or anything else the workflow
  [reports](budget.md#how-spending-is-measured);
- **resources** — how many CPUs and GPUs it may use at once.

AuCaM sets each amount separately, using the first of these that applies:

1. the controller's amount for this launch (`LaunchRequest.spending_limit`,
   `resources`);
2. what AuCaM learned, once 3 workflows of the type have succeeded
   (`min_cost_samples`):
    - spending limit: what they spent on average, **+ 25 %**. Workflows ended
      with `FINISH` are left out, because they stopped early;
    - resources: each one's peak use, averaged over those workflows, **+ 25 %**
      and rounded up. This needs workflows that report `cpus_in_use` /
      `gpus_in_use`;
3. after a workflow of the type was cancelled at its limit, that limit
   **+ 25 %**;
4. the type's starting value (`WorkflowConfig.spending_limit`, `resources`).

`learn=False` on a type skips steps 2 and 3. A request whose amount does not fit
what is left waits while other workflows run, and is dropped once nothing else
runs; AuCaM never shrinks an amount to make it fit. Set `budget_floor` on a type
to drop launches too small to do useful work.

## AI policies

A language model or an agent can take part in a campaign's decisions, in two
places:

- **the controller** — what to launch or cancel, what the goals are, and when to
  stop;
- **the scheduling policy** — which workflow type starts next, and how much
  budget it gets.

If the model fails, AuCaM's built-in rules and the default scheduler take over,
so the campaign keeps running.

Use [`LLMSchedulingPolicy`](api/aucam/scheduler.md) for language models, and
[`ADRController` and `ADRSchedulingPolicy`](api/aucam/adr.md) for radical.adr.

## Load-aware launching

With telemetry on, the number of workflows that may run follows the allocation,
between 1 and `max_concurrent_workflows`: fewer when tasks back up in the
backend, more while the nodes are below `target_utilization`. Set
`max_concurrent_workflows` to the most the allocation should ever run, and
`target_utilization=None` to keep the number fixed.

## Writing your own policy

Subclass `SchedulingPolicy` and override what you need:

| Method | Purpose |
|---|---|
| `select(...)` | Which queued requests start. Runs whenever a slot frees up, so keep it fast |
| `value(workflow_type, ctx)` | Multiplies a type's learned amount, to give better types more |
| `size(request, ctx)` | The whole sizing rule |
| `refresh(ctx, queued, obs)` | Slow work, such as a model call; runs in the background |
| `on_outcome(...)` | Learn from each finished workflow |
| `state()` / `restore(state)` | Keep what was learned across a restart |

A sizing rule can learn from `ctx.allocations`: what each finished workflow got,
and the **progress** it brought. Progress is the controller's `progress()` for
the workflow itself, plus credit for the progress of later workflows it led to.
Skip records that are still `pending`, and treat `cancelled_at_limit` as "the
limit was too low". `AllocationLearner` in
[`campaigns/demo_campaign/scheduler.py`](https://github.com/radical-cybertools/aucam/blob/devel/campaigns/demo_campaign/scheduler.py)
is a working example.
