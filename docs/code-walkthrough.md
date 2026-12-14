# Code walkthrough

A map of the code for contributors: what each module holds and the main paths
through it. Concepts, components and the reasons behind them are in the [architecture overview](architecture-overview.md),
planned work in [known gaps](known-gaps.md), and budget internals in
[budgets and spending](budget.md) §8–9.

---

## Module map

| Module | Holds |
|---|---|
| `src/aucam/__init__.py` | What AuCaM promises its users: every public name, and `__all__` (the API snapshot guards it — see CONTRIBUTING.md) |
| `src/aucam/manager.py` | `CampaignManager`: `run(spec)` (engine set-up, one campaign, its outcome), `stop()`, signal handling |
| `src/aucam/campaign.py` | `_CampaignInstance`: runs one campaign — state, scheduler loop, policy cycle, goals, shutdown; the rest comes from the mixins below |
| `src/aucam/_launching.py` | `LaunchMixin`: futures, the command-line wrapper, sizing, free capacity |
| `src/aucam/_finishing.py` | `FinishMixin`: `_on_done` — results, hooks, allocation history, dependencies |
| `src/aucam/_accounting.py` | `AccountingMixin`: costs, spending so far, task telemetry |
| `src/aucam/_cancelling.py` | `CancelMixin`: cancel, pause, the automatic cancel rules |
| `src/aucam/_checkpointing.py` | `CheckpointMixin`: build / restore checkpoints, adopt workflows after a restart |
| `src/aucam/_campaign_support.py` | Module-level helpers and `_WorkflowInstance` (per-workflow state) |
| `src/aucam/_asyncflow.py` | The AsyncFlow internals AuCaM uses, in one place |
| `src/aucam/controller.py` | `CampaignController` base class, `CancelRule`, `LaunchRule`, `Goal`, `PolicyResult` |
| `src/aucam/scheduler.py` | `SchedulingPolicy` (FIFO base; `size()` sizes each workflow), `FIFOSchedulingPolicy`, `BanditSchedulingPolicy` (UCB1), `RankingSchedulingPolicy` and `LLMSchedulingPolicy` (AI ranking, `refresh()`), `SchedulingContext`, `SizingContext` |
| `src/aucam/adr.py` | `ADRController`, `ADRSchedulingPolicy`: bridges to radical.adr policies |
| `src/aucam/queue.py` | `WorkflowQueue`: priority heap with aging |
| `src/aucam/budget.py` | `BudgetAllocator`: the campaign's spending ledger |
| `src/aucam/spec.py` | `CampaignSpec`, `CampaignBudget`, `WorkflowConfig`, `WorkflowDependency` |
| `src/aucam/types.py` | `WorkflowResult`, `LaunchRequest`, `Allocation`, `AllocationRecord`, `CampaignOutcome`, snapshots and enums |
| `src/aucam/summary.py` | `format_campaign_summary`: the end-of-campaign summary as text, which `CampaignSpec.summary_path` writes to a file |
| `src/aucam/reporter.py` | `WorkflowReport`, `WorkflowReporter` (interface), `LocalDictReporter`, `Message` |
| `src/aucam/data_backend.py` | `DataBackend` protocol; `LocalDictBackend`, `RadexDragonBackend`, `RhapsodyRedisBackend` and their reporters |
| `src/aucam/checkpoint.py` | `CampaignCheckpoint` and its JSON read/write |
| `src/aucam/profiler.py` | `BlockProfiler`, `TaskProfiler`: optional CPU/memory sampling inside workflows |
| `src/aucam_client/` | `Reporter` and the `aucam-report` command for command-line workflows (any language) |
| `campaigns/` | Example campaigns: `demo_campaign` (API walkthrough, all capabilities), `hpc_campaign` (production HPC example), `ddsim_aucam` (DeepDriveSim integration) |

---

## Main paths

### Running a campaign — `CampaignManager.run(spec)`

```
run(spec)
├── WorkflowEngine.create(backend)   a local backend if none was given; telemetry if enabled
├── _CampaignInstance(spec, BudgetAllocator(), flow).run()   as a task; SIGTERM/SIGINT → stop()
├── _outcome()                       CampaignOutcome from the instance, controller and ledger
└── flow.shutdown()                  the backend too, unless it was passed in
```

`stop()` cancels the campaign task; the instance shuts down gracefully and the
outcome has `exit_reason="signal"`. One `run()` at a time; the manager can run
again after it returns.

### One campaign — `_CampaignInstance.run()`

```
run()
├── restore from checkpoint (if any), else enqueue the initial requests
├── _scheduler_loop()   ─┐ two asyncio tasks
├── _policy_loop()      ─┘
└── _shutdown(reason)
```

- **`_policy_loop()`** wakes every `policy_interval_s` or when a workflow
  finishes and calls `_run_policy_cycle()` (an exception there is logged and
  the cycle skipped; `max_consecutive_errors` failed cycles in a row end the
  campaign with `controller_failed`):
  `_collect_live_reports()` → `_collect_telemetry()` → `controller.observe()`
  → `_decide()` (the controller's `decide()` or awaited `decide_async()`, or
  the built-in rules if it raises or exceeds `decide_timeout_s`) → `_apply_auto_cancels()` (stale
  reporter, wall time, per-workflow limits)
  → apply decisions (CANCEL / PAUSE / RESUME, `cancel_queued`, new requests,
  goal changes) → `_start_refresh()` (the policy's `refresh()` in the
  background; model usage via `_collect_usage()`) → write checkpoint → end if `terminate` (`goals_satisfied` if
  the controller's `is_goal_reached()`, else `controller_terminate`) or all goals
  met (`goals_satisfied`).
- **`_scheduler_loop()`** calls `_drain_queue()` whenever a slot frees up or a
  request arrives (at least every 2 s): stop if the spending limit is reached;
  otherwise launch CRITICAL requests, then the requests the `SchedulingPolicy`
  selects, within the workflow-count limits. Each request is sized
  (`_size()` → the policy's `size()`) and launched only if its spending fits
  what is left of the budget (`BudgetAllocator.shortfall()`) and its resources
  fit the free capacity (`_free_capacity()`); one that does not fit waits while
  others run and is dropped once nothing runs, and the policy is asked again
  without it. It also ends the campaign on `spending_limit` (nothing
  running, and the limit reached or nothing queued fits) and `campaign_idle`
  (`idle_exit_s`).

### Launching a workflow — `_launch()`

```
_launch(request)
├── _held_estimate() → BudgetAllocator.set_in_flight()   its limit, else its estimate
└── _make_future()
    ├── Python block:  _run_as_block(block)            reporter / flow= / context= injected
    └── launch_cmd:    _run_as_block(_cmd_block)       one executable task: _wrap_cmd() → bash -c 'export …; exec cmd'
```

Every workflow is one AsyncFlow block. `_run_as_block()` maps the block's uid
to the workflow (`_wf_tags`) so task telemetry events can be charged to it
(`_on_task_event()`). The future's done-callback `_on_done` (inside
`_launch()`):

1. maps the outcome to a `returncode` (0 / −1 cancelled / exit code);
2. charges spending (`_compute_workflow_spent()`, unless charged per task) and
   updates the learned cost (`_update_type_cost()`, successful runs only);
3. builds the `WorkflowResult` and passes it, in this order, to
   `SchedulingPolicy.on_outcome()` and `controller.on_complete()`;
4. raises the type's next limit after a cancel at the limit
   (`_raise_after_limit_cancel()`) and records the allocation, its progress
   and credit (`_record_allocation()`, `controller.progress()`);
5. calls the workflow's `on_completion` hook and `_check_dag()` (dependencies).

### Dependencies — `enqueue()` and `_check_dag()`

`enqueue()` holds requests for a dependency target in `_dep_pending` until the
target is unlocked (`_dep_satisfied`). `_check_dag()` runs on every finished
workflow: if a dependency's condition passes, it unlocks the target, releases
held requests, or adds one new request.
These are dependencies between workflow types at campaign level, with
conditions on results. Dependencies between tasks inside one workflow use
AsyncFlow's own (pass one task's future to another).

### Reporting — `DataBackend`

A Python workflow gets `backend.make_reporter(wf_id)` and calls `emit()`;
command-line workflows use `aucam_client` with Redis or Dragon. Each policy
cycle `_collect_live_reports()` reads `get_report()` for every running workflow;
PAUSE / RESUME, and CANCEL for a graceful cancel (`_cancel()`, with a timer that
cancels the block when the grace period ends), go out with `write_signal()`.
`PolicyResult.messages` go out with `send_message()` (`_send_messages()`): one
`<wf_id>:messages` list per workflow, written only by AuCaM, and a
`<wf_id>:messages_read` cursor written only by the workflow, so neither side
needs a lock; AuCaM drops read messages on its next send. Sticky values
(`_sticky`, per type) go into `context["messages"]` / `CM_MESSAGES` at launch
(`_make_future()`, `_cmd_env()`) and into the checkpoint.

---

## Extension points

| To add | Implement | Pass it via |
|---|---|---|
| Decision logic | subclass `CampaignController` (`observe`, `decide` or `decide_async`, `on_complete`, `progress`, `get_summary`, `goals`, `state` / `restore`, `take_usage`) | `CampaignSpec.controller` |
| Scheduling policy | subclass `SchedulingPolicy` (`select`; optionally `on_outcome`, `size`, `value`, `refresh`, `state` / `restore`, `take_usage`), or `RankingSchedulingPolicy` (`refresh` calls `set_ranking`) | `CampaignSpec.scheduling_policy` |
| Data channel | the `DataBackend` protocol and a `WorkflowReporter` | `CampaignSpec.data_backend` |

## Tests

`tests/` covers each area; start with `test_design_alignment.py` (design rules),
`test_new_features.py` (budget features, idle exit), `test_launch_cmd.py` and
`test_aucam_client.py` (command-line workflows), `test_spending_ledger.py` and
`test_task_level_accounting.py` (accounting).

## Figures

The figures in `docs/figures/` are generated, so they can be redrawn when the
code changes (the scripts need matplotlib: `pip install matplotlib`):

| Figure | Script |
|---|---|
| `aucam-architecture.png` | `python docs/figures/src/architecture.py` |
| `aucam_budget_burn.png`, `aucam_bandit_budget.png`, `aucam_run_limit.png` | `python campaigns/hpc_campaign/figures/doc_figures.py` (real runs, ~1 min) |
| `aucam_impact.png` | `campaigns/hpc_campaign/figures/run_impact.py --json-out …`, then `figures/gen_impact_fig.py` |
