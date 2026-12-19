# Budgets

A campaign has two kinds of limit: what runs **at once**, and what is spent **in
total**.

```python
CampaignBudget(
    max_concurrent_workflows=4,
    max_concurrency_per_workflow=2,  # per type; WorkflowConfig.max_running overrides it
    capacity={"cpus": 64, "gpus": 4},  # the allocation's resources (required)
    spending={"cpu_hours": 100.0, "llm_tokens": 2e6},  # in total (optional)
)
```

A spending dimension is `cpu_hours`, `gpu_hours`, or any other quantity your
workflows report. Limit run time with `max_wall_time_s`, not a `wall_hours`
dimension.

Each workflow also gets its own spending limit and resources when it starts; see
[how much each workflow gets](scheduling.md#how-much-each-workflow-gets).

## How spending is measured

AuCaM runs every workflow as one AsyncFlow *block*, so AsyncFlow's telemetry can
show what each workflow is doing and what it uses. Turn it on with
`CampaignManager(enable_telemetry=True)`.

To charge a workflow, AuCaM uses the best source it has:

| Source | What is charged |
|---|---|
| **Telemetry** | What AsyncFlow's telemetry shows the workflow used |
| **Reports** | The totals in the workflow's last report |
| **Resources × time** | The CPUs / GPUs it was given × its run time |

- **Reports** must say what the workflow has spent since it started, because
  AuCaM charges the last one and does not add them up. A workflow that uses 100
  tokens per step reports 100, then 200, then 300, and is charged 300. AuCaM
  trusts these numbers, so report spending only from code you trust.
- **Resources × time** applies to CPU- and GPU-hours only. A dimension such as
  `llm_tokens` that no workflow reports is never charged.
- A **command-line workflow** may first wait for free CPUs or GPUs after AuCaM
  launches it. That wait is not charged, as long as AuCaM can tell when the
  program really started: from telemetry, or from its first report. So send a
  report as soon as the program starts.

## How limits are enforced

**Before a workflow starts.** It launches only if
`spent + in flight + its own limit ≤ campaign limit`, where *in flight* is what
the running workflows are held at.

**While it runs.** The workflow can read its own limit, in
`context["spending_limit"]` or `CM_SPENDING_LIMIT_<DIM>`. Every policy cycle,
AuCaM cancels a workflow that:

- has spent more than its limit. Its result then has `over_budget=True`;
- uses more CPUs / GPUs at once than it was given. Its result then has
  `over_resources=True`.

Your controller receives the result in
[`on_complete()`](controller.md#your-own-logic) and can use these flags, for
example for logging or to decide what to launch next.

![Per-workflow spending limit](figures/aucam_run_limit.png)

*Two types with a 3 CPU·s limit per workflow. `steady` sizes its work to fit;
`runaway` ignores the limit and is cancelled as it passes it.*

!!! warning "A workflow can overshoot its limit"
    AuCaM checks once per policy cycle, so a workflow can pass its limit by what
    it spends in one `policy_interval_s` plus its grace period, and the campaign
    by as much. A workflow that must stay within its limit should check it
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

*The same workflows against a 24 CPU·s limit. A: each workflow's limit is held
against the campaign, which ends at 23.0. B: the workflows' limits do not name
CPU-hours, so AuCaM steps in only once spending passes the limit; it ends at
24.4.*

## What the controller sees

`obs["budget"]` holds the ledger every policy cycle:

| Key | Content |
|---|---|
| `limits`, `spent`, `in_flight` | Per dimension |
| `capacity` | `total`, `in_use` and `free`, per resource |
| `burn` | Per limited dimension: `remaining`, `fraction_left`, `rate_per_hour`, `projected` (with the queued requests), `hours_to_limit` |
| `by_type` | Per type: counts, `spent`, `avg_cost`, `cost_per_completed`, `mean_score` |

After the campaign, spending is in `CampaignOutcome.spent` and
`WorkflowResult.spent`.

## In the log

| Line | Meaning |
|---|---|
| `[SPEND] wf_done … method=…` | What a finished workflow was charged, and how it was measured |
| `[SPEND] campaign=… budget_used=…%` | The campaign so far, every policy cycle |
| `[SCHEDULER-…] WAIT <type>` | A request does not fit yet |
| `[SCHEDULER-…] DROP <type>` | A request will never fit, or is below its `budget_floor` |
| `[WORKFLOW-…] spending limit exceeded` / `resources exceeded` | AuCaM cancels a workflow past its own limit |
| `[SCHEDULER-…] campaign spending limit exceeded` | AuCaM cancels the running workflows |
