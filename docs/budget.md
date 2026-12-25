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

AuCaM does not limit how many CPUs or GPUs a campaign may hold. The engine's
backend places tasks and decides what its nodes can take; what AuCaM bounds is
how much work it has in flight, with `max_concurrent_workflows` and
`max_waiting_tasks`.

## How spending is measured

!!! warning "Report what your workflows spend"

    A workflow that reports its own `cpu_hours` / `gpu_hours` is charged exactly
    that. A workflow that reports nothing is charged its type's declared
    `cost_rate` × its run time, which counts every second from its start whether
    it was computing or waiting. **If you want accurate numbers, have your
    workflows report their spending.** A type that declares no `cost_rate` and
    whose workflows report nothing cannot be charged at all, and AuCaM sets it
    aside rather than run it against a budget it cannot track. Charging from task telemetry instead needs the engine to put
    each task's requested resources on its task events, and **no AsyncFlow backend
    does today**. Telemetry under `DragonNativeExecutionBackend` reports more than
    the others, so that is where the capability would appear first, but do not
    assume it until you have seen it. AuCaM says so once in the log when an engine
    tags its task events but omits their resources.

To charge a workflow, AuCaM uses the first source it has, in this order:

| Source | What is charged | Needs |
|---|---|---|
| **Reports** | The totals in the workflow's last report | The workflow reports `cpu_hours` / `gpu_hours` |
| **Task telemetry** | Each task's requested resources × its duration | Telemetry on, **and** an engine that emits per-task resources |
| **Declared rate × time** | `cost_rate` × its run time | `cost_rate`, or the older `resources` |
| **Nothing** | — the type is set aside | — |

The workflow's own figure comes first because it knows what it spent, and
because on most engines it is the only exact source there is. Telemetry is still
worth turning on for what it does do: task counts, which keep AuCaM from
outrunning the backend's queue; node utilization, which it reports to your
controller; and accurate run times when a block's first task waits in a queue.

When both a report and task telemetry exist and they disagree by more than 20 %,
AuCaM logs it. The outcome shows the reported figure while the campaign was
charged the measured one, so the two will not add up: the workflow is
misreporting, and that is for its author to fix.

- **Reports** must say what the workflow has spent since it started, because
  AuCaM charges the last one and does not add them up. A workflow that uses 100
  tokens per step reports 100, then 200, then 300, and is charged 300. AuCaM
  trusts these numbers, so report spending only from code you trust.
- **`cost_rate`** is a rate per hour of run time, in the campaign's own budget
  dimensions: `cost_rate={"cpu_hours": 32.0}` charges 32 CPU-hours for every hour
  a workflow of that type runs. It is a fallback and nothing more. AuCaM takes it
  as given and never learns, averages or corrects it, so a wrong figure stays
  wrong for the whole campaign — which is the reason to report instead.
- **`resources`** is the older spelling of the same idea, and is used only when
  there is no `cost_rate`: `resources={"cpus": 32}` means 32 CPU-hours an hour. It
  can only ever express CPU- and GPU-hours, so a campaign budgeted in anything
  else (node hours, `llm_tokens`) needs `cost_rate`.
- The two differ in one way that matters. `cost_rate` is read from the type and
  used as written. `resources` is an amount AuCaM sizes, so with `learn=True` it
  rises towards the peak use the type has shown, and the rate charged to an
  unmeasured run rises with it. A campaign that wants a fixed, predictable
  fallback should declare `cost_rate`, or set `learn=False`.
- A dimension that nothing reports and no rate covers is never charged.
- For **declared rate × time**, run time counts from the start of the workflow, even if
  its first task then waits for free CPUs or GPUs. If that can happen, set
  `max_start_wait_s` on the type: AuCaM then counts from the first task that starts
  (seen in telemetry) or the first report, whichever comes first, and cancels a
  workflow that waits longer. Without telemetry, send a report as soon as the work
  starts.

## How limits are enforced

**Before a workflow starts.** AuCaM sets its whole spending limit aside, and
starts it only if that fits the campaign's limit. Say the campaign may spend 100
CPU-hours, has spent 60, and has set 30 aside for running workflows: a workflow
with a limit of 10 can start, one with a limit of 20 has to wait.

**While it runs.** The workflow can read its own limit, in
`context["spending_limit"]`. Every policy cycle,
AuCaM cancels a workflow that has spent more than its limit. Its result then
has `over_budget=True`.

A workflow that uses more CPUs or GPUs at once than it was given is **not**
cancelled: the engine's backend places tasks and decides what its nodes can
hold, and AuCaM tracks the budget.

Your controller receives the result in
[`on_complete()`](controller.md#your-own-logic) and can use these flags, for
example for logging or to decide what to launch next.

![Per-workflow spending limit](figures/aucam_run_limit.png)

*Two workflow types with a limit of 3 CPU-seconds each. `steady` plans its work to
stay within the limit. `runaway` ignores it, and is cancelled as it passes it.*

!!! warning "A workflow can overshoot its limit"
    AuCaM checks only once per policy cycle. Until the next check, and during its
    grace period, a workflow can spend more than its limit, and so can the
    campaign. A workflow that must not do this should read its limit and stop by
    itself, as the example campaigns do.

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

| Line | Meaning |
|---|---|
| `[SPEND] wf_done … method=…` | What a finished workflow was charged, and how it was measured |
| `[SPEND] campaign=… budget_used=…%` | The campaign so far, every policy cycle |
| `[SCHEDULER-…] WAIT <type>` | A request does not fit yet, and waits |
| `[SCHEDULER-…] DROP <type>` | A request can no longer fit, or would get less than its `budget_floor` |
| `[WORKFLOW-…] spending limit exceeded` | AuCaM cancels a workflow past its own spending limit |
| `[SCHEDULER-…] campaign spending limit exceeded` | AuCaM cancels the running workflows |
