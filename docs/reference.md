# Configuration reference

Every setting and result field. Classes and methods are in the
[API reference](api/aucam/manager.md).

!!! note "Field names are checked"

    `CampaignSpec` and `WorkflowConfig` reject a field they do not define, so a
    misspelled or renamed setting raises instead of being quietly ignored. If
    you get `Extra inputs are not permitted`, the name is on this page: check
    it against the table. `scheduling_policy`, not `policy`; `reserve_after_s`,
    not `reserve_after`; `dependencies` belongs on `CampaignSpec`, not on a
    `WorkflowConfig`.

## CampaignSpec

| Field | Default | Meaning |
|---|---|---|
| `name`, `budget`, `controller`, `workflows` | — | Required |
| `dependencies` | `[]` | [Dependencies](workflows.md#dependencies) between workflow types |
| `policy_interval_s` | 60 | Seconds between policy cycles; one also runs whenever a workflow finishes |
| `scheduling_policy` | `BanditSchedulingPolicy` | [Scheduling](scheduling.md) |
| `data_backend` | `LocalDictBackend` | [Data backends](workflows.md#data-backends) |
| `summary_path` | `None` | Where to write the [summary file](running.md#the-summary-file) |
| `checkpoint_dir` | `None` | Turns on [checkpoints](running.md#checkpoint-and-restart) |
| `learn_from_last_run` | `False` | After a finished run of the same name, start with what it learned |
| `cancel_grace_s` | 0 | Default [grace period](running.md#cancelling-gracefully) for all types |
| `decide_timeout_s` | `None` | Longest `decide()` may take before the built-in rules step in |
| `idle_exit_s` | `"auto"` | End after this long idle. `"auto"`: 5 s or `policy_interval_s`, whichever is longer; `None`: never |
| `max_consecutive_failures` | `None` | End after this many failed workflows in a row |
| `max_relaunch_wait_s` | 60 | Longest a type that [keeps failing](running.md#a-type-that-keeps-failing) waits before its next launch; 0: no wait |
| `min_cost_samples` | 3 | Successful workflows of a type before AuCaM uses what it learned |
| `shutdown_timeout_s` | 120 | Longest to wait for running workflows at shutdown |
| `age_threshold_s` | 300 | `NORMAL` requests that wait longer become `HIGH` |
| `reserve_after_s` | `None` | Seconds a request may go unlaunched on budget before AuCaM [keeps a slot for it](scheduling.md#keeping-a-slot-for-a-request-that-is-waiting-on-budget) |
| `max_queue_depth` | 50 | Warns above this; requests are still queued |

## CampaignBudget

| Field | Default | Meaning |
|---|---|---|
| `max_concurrent_workflows`, `max_concurrency_per_workflow` | — | Required: workflows at once, in total and per type |
| `spending` | `{}` | Limit per dimension for the whole campaign |
| `on_limit` | `"cancel"` | At the limit, cancel running workflows, or let them `"finish"` |
| `max_waiting_tasks` | `None` | Run fewer workflows above this many tasks waiting to run, one more below half of it. `None`: 2 × `max_concurrent_workflows` |

## WorkflowConfig

| Field | Default | Meaning |
|---|---|---|
| `name` | — | Required |
| `workflow` | — | Required: the [workflow itself](workflows.md#writing-a-workflow), an async function that takes `flow` |
| `spending_limit` | — | Required: what one workflow may spend, at first. Each amount must be above 0; leave out a dimension the type does not spend |
| `resources` | `{}` | The allocation one workflow is given: CPUs / GPUs it may use at once. Also the rate it is charged at, one unit per hour, when it reports nothing |
| `cost_rate` | `{}` | Replaces that rate, all of it: a dimension you leave out is no longer charged by `resources`. For a node billed as a whole, or a dimension that is not hardware, e.g. `{"cpu_hours": 32.0}`. Charged per hour of run time whatever the allocation, and never learned |
| `learn` | `True` | `False` keeps `spending_limit` and `resources` fixed |
| `budget_floor` | `{}` | Drop launches whose limit is below this; a learned limit is raised to it. Above this type's own `spending_limit` it only launches where a request names at least the floor, and AuCaM warns |
| `launch_on_start` | `True` | Queue one request when the campaign starts |
| `max_running` | `None` | Most workflows of this type at once. `None`: `max_concurrency_per_workflow` |
| `max_wall_time_s` | `None` | Cancel a workflow that runs longer |
| `max_start_wait_s` | `None` | Cancel a workflow whose first task has not started in time. Needs telemetry or an early report: without either, AuCaM cannot tell that it started |
| `stale_timeout_s` | `None` | Cancel a workflow that stops reporting, after its first report. A pause does not count |
| `cancel_grace_s` | spec's | Seconds to save and exit after CANCEL |
| `supports_pause` | `False` | The workflow handles PAUSE and RESUME. [Pausing stops work, not spending](running.md#pausing-a-workflow) |
| `pause_timeout_s` | `None` | Cancel a workflow that does not react to PAUSE in time. Longer than one of its steps, or PAUSE becomes a cancel |
| `backends` | `[]` | Names of the [backends](workflows.md#choosing-a-backend) its tasks are routed to, checked before the start |
| `survives_restart` | `False` | Its program may outlive AuCaM: [follow it](running.md#checkpoint-and-restart) after a restart |
| `on_completion` | `None` | Plain function called with each `WorkflowResult`, for side effects |

## WorkflowResult

| Field | Meaning |
|---|---|
| `workflow_id`, `workflow_type` | Which workflow |
| `returncode` | 0 completed, −1 cancelled, anything else failed: the `returncode` of the exception that ended the workflow, or 1 |
| `wall_time_s` | Time since launch |
| `final_score`, `final_metrics` | From the last report |
| `spent`, `spending_limit`, `resources` | What it was charged, and what it was given |
| `over_budget` | Cancelled for spending past its own limit |
| `cancel` | `"graceful"`, `"forced"`, or `None` if not cancelled |
| `finished`, `reason` | Ended by the controller with `FINISH`, and the reason given for `FINISH` or `CANCEL` |
| `resource_profile` | Measured CPU and memory use on the node the workflow ran on, when available |

## CampaignOutcome

| Field | Meaning |
|---|---|
| `campaign_name`, `exit_reason`, `goal_reached` | Which campaign, and [how it ended](running.md#how-a-campaign-ends) |
| `completed`, `cancelled`, `failed`, `finished` | Counts per type; `finished` are completions ended with `FINISH` |
| `elapsed_s`, `spent`, `model_usage` | Time, spending and tokens |
| `summary`, `goals` | The controller's summary, and the goals at the end |
| `budget_cancels` | How many workflows were cancelled for spending past their own limit |
| `unfit_dropped` | How many requests were dropped because they did not fit the budget |
| `quarantined` | Types [set aside](running.md#when-a-type-is-set-aside), each with the reason |
| `quarantine_dropped` | Queued requests dropped with them |
| `uncharged` | Per type, what AuCaM could not charge it for: limited by the campaign, not reported and with no rate |
| `stranded` | Types that can never run: every source of their dependency was set aside, or is itself stranded further up the chain |
| `stop_reasons` | Per type, the [reasons](controller.md#what-the-controller-returns) the controller gave for `CANCEL` and `FINISH`, and how often each |
| `controller_errors` | How often `decide()` failed or timed out |
| `report_issues` | Reported values that AuCaM had to ignore, counted once per workflow and field |
| `goals_without_data` | Goal metrics that never had a number, and why |
| `failure_examples` | The first error of each workflow type |
