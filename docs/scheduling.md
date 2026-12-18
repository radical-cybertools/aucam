# Scheduling

When a slot frees up, the scheduling policy chooses which queued request starts
and how much it gets. CRITICAL requests always go first, and NORMAL requests
that wait longer than `age_threshold_s` become HIGH.

| Policy | Behaviour |
|---|---|
| `BanditSchedulingPolicy` (default) | Learns which workflow types succeed and favours them |
| `FIFOSchedulingPolicy` | Queue order |
| `LLMSchedulingPolicy`, `ADRSchedulingPolicy` | A language model or an ADR policy ranks the types |

Pass an instance as `CampaignSpec.scheduling_policy`. Reuse the instance in the
next campaign's spec to keep what it learned.

## The bandit

The default is a UCB1 bandit over workflow types. It balances trying types it
knows little about with launching those that do best, and explores less as the
budget runs down. A completed workflow earns a reward of 1, any other 0.

- `reward_fn=` changes the reward, for example to the final score.
- `cost_aware=True` lowers the reward of types that cost more than average, so
  among types that succeed equally often the cheaper one is preferred.

![Bandit and budget](figures/aucam_bandit_budget.png)

## How much each workflow gets

When a workflow starts it gets a spending limit and the CPUs / GPUs it may use.
For each, the first of these that applies:

1. the controller's amount for this launch (`LaunchRequest.spending_limit`,
   `resources`);
2. what AuCaM learned: the type's average cost or peak use **+ 25 %**, once 3
   workflows of the type have succeeded (`min_cost_samples`). The cost leaves
   out workflows ended with `FINISH`, which stopped early;
3. after a workflow of the type was cancelled at its limit, that limit
   **+ 25 %**;
4. the type's starting value (`WorkflowConfig.spending_limit`, `resources`).

`learn=False` on a type skips steps 2 and 3. A request whose amount does not fit
what is left waits while other workflows run, and is dropped once nothing else
runs; AuCaM never shrinks an amount to make it fit. Set `budget_floor` on a type
to drop launches too small to do useful work.

## AI policies

Policies that ask a model do so in the background, once per policy cycle, so
launches never wait for an answer. Until a ranking arrives, or after errors, the
`fallback` policy decides (by default a bandit).

`LLMSchedulingPolicy` works with any OpenAI-compatible endpoint. It sends a short
JSON summary of the campaign and reads back a ranking:

```python
LLMSchedulingPolicy(model="llama3", endpoint="http://localhost:11434/v1")
```

The key comes from `api_key=`, `$AUCAM_LLM_API_KEY` or `$OPENAI_API_KEY`.

An ADR policy can make the campaign's decisions and rank the types in one call:

```python
adr = ADRController(MyADRPolicy(), goal_type="analysis", goal_n=50)
spec = CampaignSpec(
    ...,
    controller=adr,
    scheduling_policy=ADRSchedulingPolicy(controller=adr),
    decide_timeout_s=30.0,
)
```

The tokens these use are in `CampaignOutcome.model_usage`. They are charged to
the budget only if the campaign limits `llm_tokens`.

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
