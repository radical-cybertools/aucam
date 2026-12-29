# Budgets

A campaign has two kinds of limit: what runs **at once**, and what is spent **in
total**.

```python
CampaignBudget(
    max_concurrent_workflows=4,
    max_concurrency_per_workflow=2,  # per type; WorkflowConfig.max_running overrides it
    spending={"cpu_hours": 100.0, "llm_tokens": 2e6},  # in total (optional)
)
```

`spending` can limit any quantity the workflows report. Two limits are set per
workflow type instead: `WorkflowConfig.max_wall_time_s`, how long one workflow
may run, and `WorkflowConfig.max_running`, how many may run at once.

Each workflow also gets its own spending limit when it starts; see
[how much each workflow gets](scheduling.md#how-much-each-workflow-gets).

The engine's backend places the tasks and decides what its nodes can take. What
a campaign bounds is how much work it has in flight, with
`max_concurrent_workflows` and `max_waiting_tasks`.

## How spending is measured

!!! warning "Report what your workflows spend"

    A workflow that reports its own spending is charged exactly that. One that
    reports nothing is charged its declared rate × its run time,
    counted from its start whether it was computing or waiting. **If you want
    accurate numbers, have your workflows report their spending.**

To charge a workflow, AuCaM uses the first source it has, in this order:

| Source | What is charged | Needs |
|---|---|---|
| **Reports** | The totals in the workflow's last report | The workflow reports that dimension |
| **Declared rate × time** | the rate × its run time | `resources`, or a `cost_rate` that replaces it |
| **Nothing** | nothing: the type is [set aside](running.md#when-a-type-is-set-aside) | — |

Reports come first because the workflow knows what it spent. Where there is
none, charging a declared allocation for the time it is held is what batch
schedulers do: a reserved core is unavailable to everyone else whether the
workflow uses it or not, and the cost is knowable before the run.

- **Reports** must say what the workflow has spent since it started, because
  AuCaM charges the last one and does not add them up. A workflow that uses 100
  tokens per step reports 100, then 200, then 300, and is charged 300. AuCaM
  trusts these numbers, so report spending only from code you trust.
- **`cost_rate`** is a rate per hour of run time, in the campaign's own budget
  dimensions: `cost_rate={"cpu_hours": 32.0}` charges 32 CPU-hours for every hour
  a workflow of that type runs. It is a fallback and nothing more. AuCaM takes it
  as given and never learns, averages or corrects it, so a wrong figure stays
  wrong for the whole campaign. It replaces the whole rate from `resources`, so
  list every dimension to charge: with `resources={"cpus": 32}`, adding
  `cost_rate={"llm_tokens": 2000.0}` stops the charge for CPU-hours, and
  `cost_rate={"cpu_hours": 32.0, "llm_tokens": 2000.0}` keeps it.
- **`resources`** charges in the same way when a type declares no `cost_rate`:
  `resources={"cpus": 32}` means 32 CPU-hours an hour. It reaches only CPU- and
  GPU-hours, so a campaign budgeted in anything else (node hours, `llm_tokens`)
  is charged for it only from reports, or from a `cost_rate` naming that
  dimension. A type whose `spending_limit` names a dimension that is neither
  reported nor covered by a rate is
  [set aside](running.md#when-a-type-is-set-aside):

    ```python
    await reporter.emit(
        score=answer.quality,
        metrics={"llm_tokens": tokens_used_so_far},  # the total, not the last call
    )
    ```

    A rate suits tokens less well than hours do: `cost_rate={"llm_tokens": 2000.0}`
    charges 2000 for every hour the workflow runs, whether it called a model once
    or a thousand times.

- The two differ in one way that matters. A `cost_rate` is charged exactly as the
  type declares it. `resources` is an amount AuCaM sizes, so with `learn=True` it
  rises towards the peak use the type has shown — and a run that reports nothing
  is then charged at that higher figure. A campaign that wants a fixed,
  predictable fallback should declare `cost_rate`, or set `learn=False`.
- **The rate reaches the workflow.** Each run is told what it will be charged
  at, in `context["cost_rate"]` and `CM_COST_RATE_<DIM>`, so a workflow that does
  not report can still tell what a step will cost it.

Telemetry is worth turning on for what it does do: task counts, which keep
AuCaM from outrunning the backend's queue; node utilization, which it reports
to your controller; and accurate run times when a block's first task waits in a
queue. It does not carry what a task consumed, so it takes no part in charging.

### When run time starts

Charging by rate × time needs a moment to count from. By default that is when
the workflow's block starts, so a first task that then waits for free CPUs or
GPUs is charged for the wait.

Setting `max_start_wait_s` on the type makes AuCaM charge from the moment work
really began, and give up if it never does:

- **The evidence** is the first task that starts, seen in telemetry, or the
  workflow's first report — whichever comes first.
- **Until it arrives** the charge runs from the launch, as an estimate. The first
  evidence replaces that once; later reports do not move it again.
- **If none arrives** within `max_start_wait_s` seconds, AuCaM cancels the
  workflow.

Without telemetry a report is the only evidence, so a workflow that may wait
should send one as soon as its work starts.

### Who sets the rate

A type's rate is fixed when the type enters the campaign, and nothing changes it
afterwards.

- **The spec sets it** for every type the campaign starts with.
- **A controller sets it** for a type it
  [adds mid-run](controller.md#adding-workflow-types), in the `WorkflowConfig` it
  passes. A type already in the campaign keeps the rate it has.
- **Nothing reaches it after that.** `LaunchRequest` and `Allocation` carry a
  spending limit and resources, and no rate, so neither a controller nor a
  scheduling policy can change one.

That last one is deliberate. A controller decides how much a workflow may spend
and what hardware it holds; what an hour costs stays where the campaign declared
it. One able to lower the rate could keep a campaign inside its budget by
charging it less, and the campaign's total would stop matching what the facility
bills.

## How limits are enforced

**Before a workflow starts.** AuCaM sets its whole spending limit aside, and
starts it only if that fits the campaign's limit. Say the campaign may spend 100
CPU-hours, has spent 60, and has set 30 aside for running workflows: a workflow
with a limit of 10 can start, one with a limit of 20 has to wait.

**While it runs.** The workflow can read its own limit, in
`context["spending_limit"]`. Every policy cycle,
AuCaM cancels a workflow that has spent more than its limit. Its result then
has `over_budget=True`.

Your controller receives the result in
[`on_complete()`](controller.md#your-own-logic) and can use that flag, for
example for logging or to decide what to launch next.

![Per-workflow spending limit](figures/aucam_run_limit.png)

*Two workflow types with a limit of 3 CPU-seconds each. `steady` plans its work to
stay within the limit. `runaway` ignores it, and is cancelled as it passes it.*

!!! warning "A workflow can overshoot its limit"
    AuCaM checks only once per policy cycle. Until the next check, and during its
    grace period, a workflow can spend more than its limit, and so can the
    campaign. A workflow that must not do this should read its limit and stop by
    itself, as the example campaigns do.

### With a derived rate, the spending limit is a time limit

A workflow that reports nothing is charged its rate × the time it has run, and
that is what the per-cycle check compares against its limit. So the two are the
same quantity, scaled: the workflow is cancelled at

```
limit ÷ rate × 3600 = seconds
```

A type declaring `resources={"cpus": 4}` and `spending_limit={"cpu_hours": 0.5}`
is charged 4 CPU-hours for every hour it runs, and may spend half a CPU-hour:

```
0.5 ÷ 4 × 3600 = 450 seconds
```

Changing either number changes when it stops: eight CPUs halve it to 225
seconds, and a limit of 1.0 CPU-hour doubles it to 900.

`max_wall_time_s` is a limit on that same clock — the time the workflow has run,
not the time since it was launched. Every policy cycle AuCaM cancels a workflow
that has passed it, and the campaign counts that as `walltime` rather than
`budget`:

```
[WORKFLOW-sim.3f2a91c4] max_wall_time_s exceeded ran=612.3s > 600s — auto-cancel
```

Neither limit comes first. Both are checked every cycle, so a workflow stops at
whichever is reached sooner. A type with `resources={"cpus": 4}`,
`spending_limit={"cpu_hours": 0.5}` and `max_wall_time_s=300` stops at 300
seconds, because that is less than the 450 its limit allows. Where both are
passed in the same cycle the outcome is counted as `walltime`, since that check
runs first.

For a type that reports nothing the two therefore say the same thing in different
units, and setting both means keeping two numbers in step while learning moves
only one of them. `max_wall_time_s` earns its place where they come apart:

- **a type that reports its own spending**, where a slow run can sit under budget
  indefinitely however long it takes;
- **a deadline that holds whatever the cost**, such as a job approaching its own
  wall time on the cluster.

A workflow is charged for the seconds it ran, with nothing rounded up to a whole
minute or hour: one stopped at its limit after 450 seconds is charged for 450,
and one the controller stops after 30 is charged for 30.

A limit set too low corrects itself. When a workflow is cancelled at its limit,
the next of its type is given that limit **+ 25 %**, and at least the type's starting
value:

```
[SCHEDULER-demo] sim_worker_b: cancelled at its limit — next ones get {...}
```

Without that, a limit below what one run costs would cancel every workflow of the
type and never learn anything. It applies to a declared limit until the type has
learned a cost, and to a learned one that was too low because the first workflows
were cheaper than the later ones.

**For the whole campaign.** If the campaign's total spending passes its limit,
the campaign ends with `exit_reason="spending_limit"`. `CampaignBudget(on_limit=...)`
sets what happens to the workflows that are still running:

- `"cancel"` (default) — AuCaM cancels them;
- `"finish"` — they run to the end, so the campaign can spend more than its limit.

The check before each launch normally prevents this. It can still happen when
workflows spend something that their own limits do not name. For example, if the
campaign limits `llm_tokens`, name `llm_tokens` in each workflow's
`spending_limit` too.

![Campaign spending limit](figures/aucam_budget_burn.png)

*Two campaigns with a limit of 24 CPU-seconds. In A, the workflows have CPU
limits, so AuCaM sets them aside, and the campaign ends below its limit, at 23.0.
In B they have none, so AuCaM can only step in once the limit is passed, and the
campaign ends at 24.4.*

## What the controller sees

In every policy cycle, `obs["budget"]` tells the controller where the budget
stands:

| Key | Content |
|---|---|
| `limits`, `spent`, `in_flight` | The limit, what is spent, and what is set aside for running workflows |
| `burn` | How fast the budget is used: `remaining`, `fraction_left`, `rate_per_hour`, `hours_to_limit`, and `projected`, the spending if everything queued runs too |
| `by_type` | Per type: counts, `spent`, `avg_cost`, `cost_per_completed`, `mean_score` |

After the campaign, spending is in `CampaignOutcome.spent` and
`WorkflowResult.spent`.

## In the log

Spending is logged as the campaign runs, so a finished run can be read back
without the summary file:

| Line | Meaning |
|---|---|
| `[SPEND] wf_done … method=… source=…` | What a finished workflow was charged, and where the figure came from: `source=wf_reported` or `source=resources_x_time` |
| `[SPEND] campaign=… budget_used=…%` | The campaign so far, every policy cycle |
| `[SCHEDULER-…] WAIT <type>` | A request does not fit yet, and waits |
| `[SCHEDULER-…] DROP <type>` | A request does not fit, or would get less than its `budget_floor` |
| `[WORKFLOW-…] spending limit exceeded` | AuCaM cancels a workflow past its own spending limit |
| `[SCHEDULER-…] campaign spending limit exceeded` | AuCaM cancels the running workflows |
