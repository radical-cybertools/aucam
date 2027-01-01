# Scheduling

When there is room for another workflow, the scheduling policy chooses which
queued request starts, and how much it gets. Room is four things at once:

- **a slot in the campaign** — fewer workflows running than
  `max_concurrent_workflows`, which is lowered while
  [the backend's backlog is long](#keeping-the-backlog-in-hand);
- **a slot for its type** — fewer of this type running than its `max_running`, or
  than `max_concurrency_per_workflow` where the type sets none;
- **budget for what it would be given** — what is left of the campaign's budget
  covers the spending limit it would get, counting what the running workflows
  [hold](budget.md#how-limits-are-enforced);
- **no slot held for something else** — `reserve_after_s` can
  [keep one](#keeping-a-slot-for-a-request-that-is-waiting-on-budget) for a
  higher-priority request that is waiting on budget.

A request that misses one stays queued, and the log says which:

```
[SCHEDULER-demo] WAIT sim: its allocation does not fit what is left
while others run; stays queued
```

| Policy | Behaviour |
|---|---|
| `BanditSchedulingPolicy` (default) | Highest [priority](#priorities) first; within it, learns which workflow types succeed and favours them |
| `FIFOSchedulingPolicy` | Highest priority first, then queue order |
| `LLMSchedulingPolicy`, `ADRSchedulingPolicy` | Highest priority first; within it, in the order a language model or an ADR policy ranks the types |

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

## Priorities

The controller can give each request a priority, for example
`LaunchRequest.make("sim", LaunchPriority.HIGH)`. From first to last, they are
`CRITICAL`, `HIGH`, `NORMAL` (the default) and `LOW`.

- A request starts only when no request with a higher priority can use the free slot,
  because its type is at its limit or what it is given does not fit the budget left. So
  `LOW` work can wait for as long as there is other work.
- Every built-in policy follows this. The bandit, `LLMSchedulingPolicy` and
  `ADRSchedulingPolicy` choose among the requests with the highest priority. Leave the
  priority at `NORMAL` to let them choose freely.
- `CRITICAL` skips the policy.
- With `FIFOSchedulingPolicy`, a `NORMAL` request becomes `HIGH` when it has waited
  longer than `age_threshold_s`. The others ignore this: it would bring forward the
  types they avoid.
- A policy of your own, or a `rule_fn` for `ADRSchedulingPolicy`, gets the requests in
  this order, but may choose any of them.

### Keeping a slot for a request that is waiting on budget

A request with a high priority is tried first, but it can start only when the
budget stretches to what it is given. While it waits, cheaper workflows that do
fit keep taking the slots, so a steady stream of small `LOW` work can keep a
`HIGH` request waiting. `CRITICAL` does not change that.

Set `CampaignSpec.reserve_after_s` to stop it. Once a request has gone unlaunched
for that many seconds only because the budget did not stretch, AuCaM starts
nothing of a **lower** priority until it fits:

```python
CampaignSpec(..., reserve_after_s=600)
```

It then waits for a running workflow to finish and release the budget it was
holding. Until it starts, the campaign runs below its concurrency limit: that is
the cost of the setting, and why it is off by default. Requests of the same
priority are not held back, so give the waiting one a higher priority than the
others.

## The bandit

The default policy is a *bandit* (UCB1). It learns from each finished workflow,
whoever requested it, which types do well. It mostly launches those, but keeps
trying the types it knows little about, and does so less as the budget runs down.
By default, a workflow that completes counts as 1 and any other as 0.

- `reward_fn=` changes what counts as doing well, for example the final score.
- `cost_aware=True` prefers the cheaper of two types that do equally well.

![Bandit and budget](figures/aucam_bandit_budget.png)

## How much each workflow gets

When a workflow starts, it gets:

- a **spending limit** — how much it may spend in total: CPU-hours, GPU-hours,
  LLM tokens, or anything else the workflow
  [reports](budget.md#how-spending-is-measured);
- **resources** — how many CPUs and GPUs it may use at once.

AuCaM sets each amount separately, when the workflow is about to start, so it
reflects what has been learned by then and not what was known when the request
was queued.

The controller's `LaunchRequest.spending_limit` is its intent, not the final
figure. **A spending limit is a cap**, so that amount is a floor: learning may
raise it, never lower it, because lowering a cap cancels work that was meant to
be allowed.

So, per dimension, the first of these that applies:

1. the controller's amount for this launch, raised to the learned amount below
   if that is larger (for `resources`, the controller's amount is used as
   given);
2. what AuCaM learned, once 3 workflows of the type have succeeded
   (`min_cost_samples`):
    - spending limit: what they spent on average, **+ 25 %**. Workflows ended
      with `FINISH` are left out, because they stopped early;
    - resources: the most CPUs and GPUs the workflow reported using at once
      (`cpus_in_use` / `gpus_in_use`), averaged over those workflows, **+ 25 %**
      and rounded up. A type whose workflows report neither is never resized,
      and keeps what it declares. The 25 % takes a type to at most **twice** its
      starting value: a workflow that uses all it is given would otherwise get
      more after every run, without end. Runs that used more than twice still
      get what they used. AuCaM says once when a type is held there; declare
      more in `resources` if it needs it, or set `max_growth` on the scheduling
      policy;
3. after a workflow of the type was cancelled for spending past its limit, that
   limit **+ 25 %**, or the starting value if that is larger (spending limits
   only). This also replaces a learned limit in step 2 that turned out too low;
4. the type's starting value (`WorkflowConfig.spending_limit`, `resources`).

`cost_rate` is not part of this: it is not an amount a workflow is given, but the
rate AuCaM charges a workflow that reports nothing (see
[how spending is measured](budget.md#how-spending-is-measured)). Neither a
controller nor a policy sets it — a `LaunchRequest` and an `Allocation` carry a
spending limit and resources, and no rate (see
[who sets the rate](budget.md#who-sets-the-rate)).

Set `exact=True` on a launch request to use the spending limit it names as
given, for a run that is deliberately larger or smaller than its type usually is
— a retry at double, or a target that needs more sampling. No amount of learning
about the type can know that.

A scheduling policy can scale the learned amount in step 2 for each type, as the
ADR policy does with its `value` factors, or replace these steps with its own
`size()`.

`learn=False` on a type skips steps 2 and 3. A request whose amount does not fit
what is left waits while other workflows run, and is dropped once nothing else
runs; AuCaM never shrinks an amount to make it fit. Set `budget_floor` on a type
to drop launches too small to do useful work. When the type has learned that it
costs less than its floor, its runs get the floor.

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

## Keeping the backlog in hand

With telemetry on, AuCaM adjusts how many workflows may run at once from the
backend's task backlog. The signal is the queue itself: tasks piling up unstarted
mean more workflows have been launched than the allocation can work through, and
launching more would only lengthen it. The backend places the tasks and decides
what its nodes can hold.

It starts at `max_concurrent_workflows` and, every policy cycle:

- allows a quarter fewer when more than `max_waiting_tasks` tasks of the running
  workflows are waiting to run (by default 2 × `max_concurrent_workflows`). Tasks
  that wait for another task to finish do not count: more resources would not
  start them;
- allows one more, up to `max_concurrent_workflows`, when at most half that many
  are waiting.

Running workflows are never stopped; fewer just start. Without telemetry there
are no task counts, nothing adjusts, and `max_concurrent_workflows` alone
applies. Node utilization is reported to your controller in
`obs["load"]["utilization"]`.

## Writing your own policy

Subclass `SchedulingPolicy` and override what you need:

| Method | Purpose |
|---|---|
| `select(...)` | Choose which queued requests start. It is called often, so keep it fast |
| `value(workflow_type, ctx)` | Give better types a larger spending limit: a factor for the learned one |
| `size(request, ctx)` | Decide how much a workflow gets, replacing the steps above |
| `refresh(ctx, queued, obs)` | Do slow work, such as a model call, in the background |
| `on_outcome(...)` | Learn from a finished workflow |
| `state()` / `restore(state)` | Save what was learned, and load it after a restart |

After `select()` and `size()`, AuCaM checks every request against the concurrency
limits and the budget itself. A policy cannot start more than they allow, whatever
it returns or changes in `ctx`.

If `select()` or `size()` raises an error, the campaign keeps going: requests start in
queue order, or get the default size. The error is in the log, and is counted in
`hook_errors` in its summary line.

To learn how much a workflow should get, `size()` can use `ctx.allocations`. It
lists what each finished workflow got and how much **progress** it made toward
the goal, as your controller's `progress()` reports it. See `AllocationLearner` in
[`campaigns/demo_campaign/scheduler.py`](https://github.com/radical-cybertools/aucam/blob/devel/campaigns/demo_campaign/scheduler.py)
for a working example.
