# Changelog

All notable changes to AuCaM are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

Upgrading from 0.2.0? See [Migrating from 0.2.0](https://radical-cybertools.github.io/aucam/migration/) for what the
breaking changes below mean for a campaign, and what to change.

### Changed

- ROSE and IMPECCABLE campaigns on Delta keep their runs and checkpoints under `$WORK_DIR`, as the
  other campaigns do, and no longer under `$SCRATCH`. Export `WORK_DIR` before you submit. Their
  environments are made with Python 3.13; it was the system's 3.9 when Anaconda did not load.
- A long campaign no longer slows down with every workflow that finished: its history is converted
  once for `obs["allocations"]` and the checkpoint, and each telemetry event is read once. The
  checkpoint holds one line per finished workflow and reads the same.
- A workflow type that keeps failing waits before it is launched again: 1, 2, 4 … seconds after the
  second failure in a row, up to `CampaignSpec.max_relaunch_wait_s` (60; 0 turns it off). Runs that
  failed at once were launched again without a pause, about 90 times a second. A success ends the
  wait, and other types are not held up.
- Learned CPUs and GPUs stop at twice what the type declares (`SchedulingPolicy.max_growth`). The
  25 % margin was added again after every run of a workflow that uses all it is given: 4 CPUs
  became 11. A type measured to use more than twice still gets what it used.
- A `CampaignSpec` is refused when it can not work: an amount in `spending_limit`, `cost_rate`,
  `resources` or `budget_floor` that is negative, NaN or infinite, a `pause_timeout_s` of 0 or less,
  a NaN or infinite `idle_exit_s` (use `None` for never), and workflow types that can never start
  because they depend only on each other.
- The `dev` extra installs the telemetry packages, which the test suite needs.
- IMPECCABLE campaign: `--cpus` is now `--stage-cpus`, the most CPUs one stage workflow gets. The
  old name still works. It never limited the CPUs in use at once, so the README no longer draws
  conclusions from it.
- The HPC and demo campaigns end after 3 failed runs in a row, and ROSE and IMPECCABLE after 10
  (`max_consecutive_failures`).
- **Breaking:** a campaign waits for all of its goals. With both `goal_type` /
  `goal_n` and `Goal` objects from `goals()`, whichever was reached first used to
  end it, with `exit_reason="goals_satisfied"` and the other goal unmet. The count
  is now one more goal: the built-in rules keep launching until it is reached and
  every `Goal` is met. The controller sees what is left in `obs["goals_unmet"]`.
  A controller that returns `terminate=True` still ends the campaign at once; with
  goals unmet, that is now reported as `controller_terminate`.
- The scheduling policy learns from every finished workflow:
  `SchedulingPolicy.on_outcome()` is called whoever requested it. Workflows
  launched by a dependency, at the start of the campaign or after a restart, and
  requests a controller made with its own `requester`, used to be left out, so the
  bandit never learned a type launched only by a dependency.
- **Breaking:** `CampaignManager` takes the AsyncFlow engine, instead of creating
  one from `backend=`: `CampaignManager(flow)`, with
  `flow = await WorkflowEngine.create(backend=[...])`. The engine is yours: AuCaM
  leaves it running, and you call `await flow.shutdown()`, which also shuts down
  its backends. A signal handler of your own has to be set after the engine is
  created.
- **Breaking:** every workflow is an AsyncFlow block. `WorkflowConfig.block` is
  now called `workflow`; it is required, and must accept a parameter named `flow`.
- The default `BanditSchedulingPolicy`, `LLMSchedulingPolicy` and
  `ADRSchedulingPolicy` follow priorities, as `FIFOSchedulingPolicy` does: `HIGH`
  requests start before `NORMAL`, and `NORMAL` before `LOW`, whatever their type. The
  policy chooses the type among equals. Before, they compared the types only, so a
  `LOW` request could start before a `HIGH` one. Nothing changes for a campaign
  that sets no priorities.
- A restart keeps priorities. An interrupted workflow is queued again with the
  priority it had, not as `HIGH`, and a request that has waited longer than
  `age_threshold_s` is saved with the priority it was made with.
- `max_start_wait_s` applies to every workflow type. For a type that sets it, run
  time counts from the first task event or report instead of from the start of its
  block.
- `WorkflowResult.returncode` of a failed workflow is the `returncode` or `exit_code`
  of the exception that ended it, such as `subprocess.CalledProcessError`, or 1.
- After a restart, AuCaM follows a program that kept running only if its type has
  `survives_restart=True`.
- Telemetry belongs to the engine, and the engine belongs to the driver.
  `CampaignManager.run()` uses the telemetry already started on the engine, and
  `enable_telemetry=True` starts one only when the engine has none, stopping
  afterwards only what it started itself. It used to start one unconditionally,
  which replaced any the driver had started and left it running but detached.
- A campaign running without engine telemetry says so once at the start, naming
  what is inactive: `max_waiting_tasks`, which needs task counts, and resource
  sizing from anything but `cpus_in_use` / `gpus_in_use` reports.
- `RankingSchedulingPolicy` says once, after `max_age_cycles`, when no ranking
  has ever been set. It is a base class in practice -- a subclass fills the
  ranking in `refresh()` -- so used directly, or with a subclass whose model or
  directives never answer, its `fallback` decided every cycle and the campaign
  ran as a bandit with nothing in the log to say so.
- **Breaking:** a `LaunchRequest.spending_limit` is the controller's intent, not
  the final figure: it is a floor, and learning may raise it when the type turns
  out to cost more, but never lower it, because lowering a cap cancels work that
  was meant to be allowed. It used to be used exactly as given, which switched
  learning off for a type for as long as the controller kept setting one. Set
  `LaunchRequest.exact=True` for the old behaviour. `resources` are unchanged.
- Spending is charged from the first source available: what the workflow
  reported, then its declared rate x run time. The workflow's own figure used to
  come second. It knows what it spent, and it is the only exact source there is:
  charging from task events would need the engine to put each task's resources
  on them, and nothing in the stack does -- rhapsody's task events carry
  identity, timestamps and duration, and its node sampling carries no task id.
  Telemetry stays worth turning on for node utilization, task counts and
  accurate run times.
- `WorkflowConfig.resources` is no longer required, though it stays the usual
  way to say what a workflow is given and what it is charged by. A type that
  declares neither it nor `cost_rate` is warned about when the spec is built,
  naming the budget dimensions the campaign limits.
- A workflow type that completes a run AuCaM cannot charge -- nothing reported
  and no declared rate -- is now set aside, as a structurally
  failing type already was. The budget is the one thing a campaign enforces, and
  such runs would otherwise go on against a limit that never moves while the
  final spend quietly left them out. One completion is enough; a cancelled or
  failed run does not count, since it may have ended before it could report. A
  type that is the only one left is not set aside -- there would be nothing to
  run -- and AuCaM logs that the campaign's spending will not account for it.
- `max_waiting_tasks` now works on its own. `target_utilization` was the on/off
  switch for the whole adjustment block, so removing it meant rewiring the brake:
  above `max_waiting_tasks` tasks waiting to run, allow a quarter fewer; at or
  below half of it, allow one more; between the two, hold. This is the part that
  was never about capacity -- tasks piling up unstarted means AuCaM has handed
  the backend more work than the allocation can work through, and how much work
  AuCaM has in flight is AuCaM's own business. Without telemetry there are no
  task counts and `max_concurrent_workflows` alone applies, as before.
- `CampaignSpec` and `WorkflowConfig` reject unknown fields (`extra="forbid"`)
  instead of silently discarding them. Pydantic's default meant a typo or a
  renamed setting -- `policy=` for `scheduling_policy=`, `reserve_after=` for
  `reserve_after_s=` -- vanished without a word and the campaign ran on
  defaults. `WorkflowConfig` already raised for a handful of specific removed
  names for exactly this reason; this covers the general case. The friendly
  messages for removed fields still come first.
- `nvidia-ml-py` is no longer installed with AuCaM itself, which does not use it. It comes
  with `aucam[telemetry]` and `aucam[dragon]`.

### Removed

- **Breaking:** `WorkflowConfig.launch_cmd`, `env` and `task_description`. Run a
  program from a block, as a `@flow.executable_task`; see "Running a program" in
  the documentation. The variables that AuCaM set for the program are in
  `context["cm_env"]`, except `CM_CTX_<KEY>`: pass what the program needs from
  `context` yourself.
- **Breaking:** over-use cancellation. AuCaM no longer cancels a workflow for
  using more CPUs or GPUs at once than it was given. Dragon places tasks with a
  real view of its nodes and will not oversubscribe them, and the concurrent
  backend runs on a pool sized from the machine, so this was a second, coarser
  check in front of a scheduler that knows more -- and it killed real scientific
  work on the strength of a number the campaign author had guessed. The budget
  still cancels a workflow that spends past its own limit.
  `WorkflowResult.over_resources`, `CampaignOutcome.resource_cancels` and the
  `resource_cancels` property are removed with it.
- **Breaking:** `CampaignBudget.capacity`. AuCaM tracks the budget; the engine's
  backend tracks capacity. Dragon places tasks with a real view of its nodes and
  will not oversubscribe them, and the concurrent backend runs on a pool sized
  from the machine, so AuCaM comparing declared CPUs against a declared total
  was a second, coarser gate in front of a scheduler that knows more. Passing it
  now raises `TypeError`; drop the argument. The backend decides what its nodes
  can hold, and `max_concurrent_workflows` and `max_waiting_tasks` bound what
  AuCaM has in flight. Per-type `resources` are untouched.
- **Breaking:** `CampaignBudget.target_utilization` and
  `CampaignBudget.overcommit`. Both inferred free capacity from a utilization
  average across nodes, which is what the backend measures directly. Passing
  either now raises `TypeError`; drop the argument. Node utilization is still
  collected and still reported to the controller in `obs["load"]["utilization"]`
  -- only the gating is gone.
- `SizingContext.raised_resources`, and the per-type raised-resources store
  behind it. Only over-use cancellation ever wrote to it, so it would have been a
  dead input to every scheduling policy.

### Added

- `obs["paused"]`: the workflows waiting for a `RESUME`, also after a restart.
- `CampaignOutcome.stop_reasons`: why the controller stopped workflows, per type and with
  how often. The summary file shows it, and now also the types that were set aside, with
  the requests dropped with them, and the types that could never run.
- `WorkflowConfig.backends`: names of the engine's backends a workflow type routes
  tasks to. `run()` raises `ValueError` before anything starts if the engine lacks one.
- `CampaignSpec.reserve_after_s`: when a request has waited this long for resources,
  AuCaM starts nothing of a lower priority until it fits. Without it, small
  workflows can keep a large one waiting. Off by default.
- `PolicyResult.add_workflows`: the controller can add workflow types while the
  campaign runs, so the spec need not list them all.
- `exit_reason="engine_shutdown"`: the engine was shut down under the campaign.
- `WorkflowConfig.survives_restart`.
- `aucam.__version__`.
- `context["workflow_id"]`: a Python workflow that takes `context` now knows
  which instance it is, for example to seed each one differently. It replaces
  any `workflow_id` entry of the launch request's own `context`.
- A documentation site, with an API reference:
  https://radical-cybertools.github.io/aucam/. It replaces the Markdown guides
  in `docs/`.
- Links and classifiers on the PyPI page.
- A workflow type that fails twice having produced nothing -- no report, no
  metrics, no task events, and quickly -- is set aside: its queued requests are
  dropped, later requests for it are dropped, and `obs["quarantined"]` tells the
  controller to stop asking. The rest of the campaign carries on. Before, a type
  broken by a bad backend name, a wrong signature or a missing import was
  launched again every cycle until the budget ran out, because
  `max_consecutive_failures` ends the whole campaign and is off by default.
  A failure that reported or charged anything leaves the type alone, a
  completion resets the count, and the only remaining type is never set aside.
- `CampaignOutcome.quarantined`, `.stranded` and `.quarantine_dropped`: the types
  set aside and why, the types that can never run because every source of their
  dependency was set aside, and how many requests were dropped.
- `CampaignOutcome.exit_reason` can be `goal_type_quarantined`: the goal needs a
  type that was set aside, so nothing can reach it and the campaign ends instead
  of running to its budget.
- `LaunchRequest.exact`: use the spending limit this request names as given,
  with no learning applied to it.
- `WorkflowConfig.cost_rate`: overrides the rate a workflow of this type is
  charged at when it reports nothing, in the campaign's own budget dimensions,
  e.g. `{"cpu_hours": 32.0}`. Without it the rate comes from `resources` -- the
  allocation the workflow is given -- at one unit per hour, which is unchanged.
  Declare it where a dimension is weighted rather than counted one for one, or
  is not hardware at all. Either way it is a declaration, not a measurement:
  AuCaM takes it as given and never learns, averages or corrects it.
- Each run is told the rate it will be charged at, in `context["cost_rate"]`
  and `CM_COST_RATE_<DIM>`, so a workflow that does not report its own spending
  can tell what a step will cost it without re-deriving the rate.

### Fixed

- Telemetry that does not start is a warning, and the campaign runs without it. The next run on
  that engine no longer takes the half-started telemetry for the driver's own.
- An engine that runs several campaigns with its telemetry on no longer keeps every finished one
  in memory.
- CPU and GPU hours that a workflow does not report, on an engine that measures its tasks, are what
  the tasks measured in `WorkflowResult.spent` too. They were `resources` x run time there, and
  did not add up to what the campaign was charged.
- The GPU utilization is read when only a type added during the campaign uses GPUs.
- `ADRController`: an unknown launch priority is NORMAL, with a warning. The whole decision was
  lost, its cancels too.
- `LLMSchedulingPolicy` reads a reply with braces inside its strings.
- A request dropped because its type's `budget_floor` is above what the type is given no longer
  ends the campaign with `spending_limit` while there is budget left: it could end before
  `decide()` was ever asked. It ends for its budget only when what is left is below the floor.
- An `observe()` that returns something other than a dict counts as a controller error, and the
  built-in one is used. Every cycle failed before, with `controller_errors` at 0.
- A `LaunchRequest` object that is asked for again while it waits, as in `[request] * 3`, gives
  one run each time. All but one of them were lost.
- After a restart, a program of a type with `survives_restart` that died while AuCaM was away
  is run again however long that was. If its last report was older than `stale_timeout_s`, it
  was cancelled and its work was dropped.
- A paused program stays paused over a restart, until the controller sends `RESUME`. AuCaM
  took its silence for a lost workflow, sent it CANCEL and ran it again from the beginning. If
  nothing else runs and no `RESUME` comes for ten times `stale_timeout_s` (10 minutes by default),
  it is run again, as it may have died.
- A program that AuCaM follows after a restart and that reports `done` just before AuCaM is stopped
  again counts as completed in the next run. Its report was deleted, and it was run again.
- FINISH stops a program that AuCaM follows after a restart. It counted as completed, but was
  never told to stop.
- Stopping AuCaM no longer sends CANCEL to a program it follows after a restart whose type
  has a grace period: the next run follows it again.
- A checkpoint that cannot be read is moved aside as `<name>.unreadable-<time>.json`, with an
  error in the log. The new run used to overwrite it, and with it the record of what was spent.
- HPC campaign: after a restart, an interrupted `cmd_sim_worker` is queued again at once. AuCaM
  waited for its reports, which go to the data store of the run before, and charged the wait.
- IMPRESS campaign: the even split shares out every free slot one type at a time. With several
  free at once it gave two to the same type. The README's results are measured again.
- IMPRESS campaign: a workflow type that is set aside no longer ends a `--multi-arm` campaign
  because it is listed first, and the results of every type count as progress. `--multi-arm` uses
  `max_consecutive_failures`, a restart adds to the telemetry file instead of replacing it, and
  the lines about the mock reach the log.
- DDSim campaign: a run that ends without a prediction reports no score. It reported one between
  0 and 1, which could be listed as the best.
- IMPECCABLE campaign: the paired times of `summarize.py` compare the seeds both arms finished.
- ROSE and IMPECCABLE campaigns on Delta: the environments hold a copy of Python, which Dragon
  needs. Make an existing one again.
- A `stop()` or a SIGTERM is no longer lost on Python 3.11 when it comes just as a workflow
  finishes: `asyncio.wait_for()` swallowed the cancellation there, and the campaign ran on to
  its end. A `stop()` called while `run()` is still starting telemetry is kept too, and ends
  the campaign before it launches anything.
- A campaign with `reserve_after_s` can no longer hang. When nothing ran any more and the
  reserved request still did not fit, the slot was kept for it for good, and the requests of a
  lower priority were held for ever. With nothing running, it now gets one try.
- A restored campaign asks its controller at least once before it ends for being idle. With an
  `idle_exit_s` shorter than `policy_interval_s` it could end first, with its checkpoint marked
  finished, and drop the requests waiting for a type the controller adds.
- A type that is set aside ends the campaign only if a goal still needs it. One that broke
  after its `goal_n` or its `Goal` had been reached ended a campaign whose other goals were
  still on their way, and a run that reached the goal without being chargeable ended it with
  `goal_type_quarantined` instead of `goals_satisfied`.
- A profiler takes its CPU baseline in each sampling thread, because psutil keeps one per
  thread: only the first profiler of a process was right, and every later one still counted a
  0% reading. A block shorter than the sampling interval is measured over its whole length.
- IMPRESS campaign: `--spec` with `--wall-hours` has a budget. The flag cleared the configured
  limits, and a single-spec run never worked out new ones, so it ran without any. Such a run
  also follows `on_limit` and `max_waiting_tasks`, and a limit of 0 is a limit. A `wall_hours`
  set in the configuration no longer discards the limits set beside it: they cap it.
- IMPECCABLE campaign: a restart from a checkpoint goes on with the leads, measurements and
  units it had, instead of from an empty funnel with a full pool.
- ROSE campaign: a slice gets the spending limit the controller sized for it (`exact=True`).
  Since a request's limit became a floor, what the type had learned from longer slices raised
  it. The published sweep was measured before this change.
- The demo campaign's backpressure rule starts one simulation at a time when most are being
  cancelled. With none running it left the round to the bandit, which filled every free slot.
- DDSim campaign: a batch job without its environment stops with "VE not found" instead of
  building one inside the job.
- A PAUSE or RESUME is ignored for a workflow that is being cancelled, and one the data
  backend could not take is dropped rather than retried at it. A backend keeps one signal
  per workflow, so a pause sent during a grace period overwrote the CANCEL the workflow had
  not read yet: it waited for a resume that never came and was stopped at the end of the
  grace period, having saved nothing — exactly what the grace period is for.
- A campaign ends when its goal can no longer be reached. A type whose every source was
  set aside was reported as stranded only one level down, so in a chain A -> B -> D with A
  set aside, D was never named; and a goal on a stranded type did not end the campaign, which
  ran to its budget achieving nothing. Stranding now follows the whole chain, and a goal on a
  stranded type ends the campaign as a goal on a quarantined one does.
- `CampaignOutcome.report_issues` is filled with Redis and Dragon. A report from a remote
  backend is cleaned as it is read, so the campaign's own cleaning found nothing left to
  count and the field was always empty there. Each field is counted once per workflow, not
  once per poll.
- `aucam-report emit --score -1.2e+02` works. argparse read a negative number in scientific
  notation as an option, and only `--score=-1.2e+02` got through.
- `stop()` called before the campaign has started reports `exit_reason="signal"` instead of
  `"unknown"`.
- A workflow that reports only `llm_tokens`, or any dimension other than CPU and GPU hours,
  is logged as an exact figure rather than an estimate from `resources` x run time. The log
  line only; what is charged was always right.
- A profiler's first CPU reading no longer counts as 0%. `psutil.cpu_percent()` measures
  since the previous call and has no baseline on the first one, which dragged a short
  block's average down.
- A `StopIteration` from `decide()` is reported as the controller's error. A Future refuses
  to carry one, so it surfaced as "StopIteration interacts badly with generators" from
  AuCaM's own plumbing.
- A workflow asked to stop gracefully has its CANCEL signal cleared from the data backend
  however the run then ended. A graceful cancel that ran out of its grace period, or that
  `shutdown_timeout_s` killed, has `"forced"` written over its mode before the signal is
  cleared, so the signal was left behind for a workflow that no longer exists. Visible only
  with Redis or Dragon behind the campaign.
- AuCaM warns when a workflow type's `budget_floor` is above its own `spending_limit`.
  Nothing sized from the type can then start, so the campaign ended for its spending limit
  having spent almost nothing, with only an informational line to say why. A warning and not
  an error, because such a type still runs where a request names at least the floor.
- A type with a `budget_floor` keeps running once its cost is learned. When the learned
  limit was below the floor, every later request was dropped, and the campaign ended with
  `spending_limit` with most of its budget left. The limit is now raised to the floor, if
  the budget allows. An amount named in a request is still not raised.
- A campaign no longer ends as `campaign_idle` while `decide()` or `decide_async()` is still
  running, which lost what it was about to launch. A policy cycle that finishes after the
  campaign has ended no longer replaces the final checkpoint, which made the next run resume
  a finished campaign.
- With task-level accounting, the finished tasks of a running workflow are counted once. They
  were counted twice against the campaign's limit with `on_limit="cancel"`, which ended it
  early, and again after a restart from a checkpoint.
- A NaN or infinite score counts as no score in `CostCancelRule` and in `mean_score`. After a
  NaN, the rule cancelled a workflow however much it improved, and `mean_score` stayed NaN.
- A scheduling policy whose `select()` returns a request twice no longer launches it twice.
  One that returns a request it was not given is treated as failed, and the queue's order
  decides that round; for an unknown workflow type, this used to end the campaign with a
  `KeyError`.
- HPC campaign: the throttle starts one simulation at a time while most are being cancelled.
  With none running it left the round to the bandit, which filled every free slot. And
  `cmd_sim_worker` counts all of its CPUs when it checks whether the next step fits its
  spending limit.
- The ROSE, IMPRESS and IMPECCABLE sweep scripts redraw their figures only when `results/`
  holds at least three runs of every arm shown, so a spot check no longer replaces the
  published ones. `FIGURES=1` draws anyway, `FIGURES=0` never does.
- A workflow stopped at `shutdown_timeout_s` during its grace period has `cancel="forced"`,
  not `"graceful"`.
- ROSE campaign: a target's cpus are split between its learners by giving each the minimum
  first and the rest by rank, so the best-ranked learner always gets the most. The cost of the
  minimums used to come off the best-ranked learner alone, which with enough learners dropped
  it below its neighbour. Every split changes a little, so the campaign's published table
  needs a fresh sweep.
- IMPECCABLE campaign: a `pose_decay` of 1 or more, or a `pose_refine` of 0 or less, is
  refused instead of looping for ever with no error. Both come from the mini-app's workload
  file, which an override can change.
- `LocalDictBackend.delete_report` clears the workflow's signal too, as the Redis and Dragon
  backends always have. A signal left behind for a workflow that has gone was read by whatever
  was given its id next.
- The CANCEL left for a program that survives a restart is no longer erased by the clearing of
  its own stale signal. Both were separate background writes, so whichever finished last won;
  the clear is now part of the same write, before the CANCEL. A campaign only lost the CANCEL
  when the clear outlasted the other two writes, so a slower backend made it likelier.
- `WorkflowResult.resource_profile` covers only the workflow's own node when it reports
  `node_id`. It averaged every node of the campaign.
- IMPRESS campaign: a restart from a checkpoint keeps the designs found so far, which its goal
  counts, and `--ladder` uses the short polling intervals of a quality run by default. Its
  sweep script pins `--report-interval-s` to 1.0 s, so that the published table stays
  comparable: `--ladder` becoming a quality run had silently taken the sweep's interval down
  to 0.05 s, which changes the controller's view of a run.
- A type whose first workflows were cheap no longer has all later ones cancelled. Their low
  cost became its spending limit, every normal workflow was cancelled at it, and a cancelled
  workflow teaches nothing, so that went on until the budget was used up. After such a cancel
  the next workflow gets 25 % more, and at least the type's own `spending_limit`.
- AuCaM no longer hangs when Redis or Dragon keeps a connection open but stops answering.
  It waits at most 10 s for an answer, then goes on as when the connection is refused, and
  the shutdown always ends and writes the final checkpoint. `aucam_client` also gives up,
  with an error, instead of waiting forever.
- After a restart, a followed program that was told to stop is not started again when it goes
  silent before its grace period ends.
- A launch request that cannot be used, such as one with `resources={"cpus": "four"}`, is
  dropped with an error in the log and in `failure_examples`. It ended the campaign without
  an outcome, or lost the other requests of that cycle.
- A summary that cannot be written no longer costs the campaign its outcome, and
  `get_summary()` may return any keys.
- With `pause_timeout_s`, a workflow that is paused a second time has the full time to react.
- A request that waits for a dependency is launched after a restart whose spec no longer has
  that dependency. It waited forever.
- `CampaignOutcome.model_usage` includes the usage from before a restart.
- `launch=` and `LaunchRule` no longer ask for a type that was set aside.
- With a telemetry directory, the event file is no longer read again for every workflow too
  short to have a node reading.
- A signal that arrives while a campaign is ending no longer cuts the ending short.
  Running workflows lost the rest of their grace period and the final checkpoint was
  not written, so a campaign that had reached its goal was resumed by the next run
  instead of a new one starting. The `exit_reason` stays what it was.
- `launch=` and `LaunchRule` ask for a workflow type once while it waits for a
  dependency. They added a request every policy cycle, and all of them were launched
  when the dependency was met. The controller sees such requests in
  `obs["held_requests"]`.
- A request that waits for a dependency no longer keeps a campaign with nothing queued
  or running from ending with `campaign_idle`. The log names the types that never ran.
- A `RankingSchedulingPolicy` (such as `LLMSchedulingPolicy`) that is used for a second
  campaign starts without the ranking of the first. It passed for a fresh one.
- `CampaignOutcome.finished` includes the workflows that ended with `FINISH` before a
  restart.
- An error in a scheduling policy no longer ends the campaign. When `select()` or
  `size()` raises, or returns something that cannot be used, requests start in queue
  order or get the default size. The error is logged and counted in `hook_errors`.
- `CancelRule` works with a score that is a dict. It raised instead of cancelling, and
  the launches of that cycle were lost.
- A PAUSE or RESUME that the data backend does not take is sent again in the next
  policy cycle, unless the controller has decided something else for that workflow. It
  used to be lost, together with that cycle's launch requests, new types and goals.
- A paused workflow is no longer cancelled by `stale_timeout_s`, which starts again
  with RESUME.
- A workflow that the controller ends with `FINISH` counts as completed also when it
  passes one of its limits in the same policy cycle. It counted as cancelled.
- A data backend that stops answering is logged as a warning, once a minute, and so is
  its return. It looked as if the workflows had stopped reporting.
- A goal that the last workflow the budget allows has met is no longer reported as
  missed. While a slow `decide()` was still running, the campaign could end with
  `exit_reason="spending_limit"` and `goal_reached=False`. The goals are now checked
  against every finished workflow before the budget, or being idle, ends a campaign.
- `run()` returns as soon as the campaign has ended. It could wait for the rest of
  `policy_interval_s`, 60 s by default. A workflow that finishes during a policy cycle
  now starts the next cycle at once, as documented, instead of at the next interval.
- A workflow type that was set aside is no longer launched by its dependencies.
- A value that a checkpoint cannot hold no longer keeps a campaign from ending. With
  something other than JSON in a `LaunchRequest.context`, or a `state()` that raises,
  every policy cycle failed before the goals were checked. That context entry or state
  is now left out, with a warning, and the rest is saved. NumPy values are converted.
- `WorkflowConfig.spending_limit` must be above 0. An amount of 0, below 0 or NaN used to
  mean no limit at all, and now raises `ValueError`: leave out a dimension that the type
  does not spend. In a `LaunchRequest`, the limit AuCaM gives the type applies instead,
  with a warning. A type that has learned a cost of 0 keeps its starting limit.
- An error in the controller's `get_summary()` or `is_goal_reached()` at the end of a
  campaign no longer loses its outcome. It is logged, and the outcome has an empty summary.
- CANCEL reaches a program that AuCaM follows after a restart. The signal was removed
  together with the program's report, so without a grace period the program ran on. It is
  sent as well to a program that is given up as lost and started again. Stopping AuCaM
  itself does not stop such a program unless its type has a grace period.
- A limit in something a workflow does not report is no longer ignored. AuCaM took a
  workflow as charged when it could charge it for anything, so in a campaign limited
  in `llm_tokens` a few CPU-seconds from `resources` were enough: the tokens counted
  as zero, and the campaign ran on past its limit with nothing in the log. Each
  dimension that a type's `spending_limit` names and the campaign limits must now be
  reported, 0 included, or have a charge rate. If not, the type is set aside after
  its first completed run, as a type that could not be charged at all already was.
  AuCaM warns about it when the spec is built and when a controller adds a type, and
  `CampaignOutcome.uncharged` names what is missing from `spent`.
- A campaign stopped by a signal, by `CampaignManager.stop()` or by its engine
  shutting down continues after a restart, as it does after a crash. Its last
  checkpoint used to be written after the queue was emptied and the running
  workflows were cancelled, so a restart had neither.
- `LaunchRequest.exact` survives a restart.
- A workflow always has a spending limit. When a policy's `size()` returns an
  `Allocation` that leaves out a dimension, the default sizing fills it in; the run
  used to have no limit there, and nothing was held against the campaign for it.
- A scheduling policy that changes `ctx.max_running_by_type` in `select()` no longer
  changes the per-type limits AuCaM enforces.
- `CampaignManager.run()` returns only when the campaign has really finished.
  - When `max_consecutive_failures` ended a campaign, it returned while the other
    workflows were still in their grace period, so they could lose the state they
    were saving, and were missing from the outcome.
  - It did not wait for its last writes to the data backend. A caller that shut
    the Dragon or Redis store down next could have them reconnect to it. It now
    waits up to 10 s.
- Load-aware launching counted tasks still waiting for their dependencies as a
  backlog, so a workflow that creates a chain of tasks up front could lower how
  many workflows may run, on idle nodes. Such tasks are now counted apart, as
  `blocked` in `obs["tasks"]`, and do not lower it.
- A workflow ended with `FINISH` no longer counts towards its type's learned
  cost. It stopped early, so it made later workflows of the type look cheaper
  than they are.
- A goal whose metric never gets a usable value, for example because its name is
  misspelled, is now always in `CampaignOutcome.goals_without_data` and logged
  as a warning. Goals with `count` above 1, and any goal listed after an unmet
  one, were left out, so a campaign could run on without saying that its goal
  was out of reach.
- NumPy scalars such as `np.float32` count as numbers for goals,
  `CostCancelRule` and a type's mean score. They used to be ignored, so a goal
  was never met, and `CostCancelRule` cancelled workflows whose score was
  improving.
- When `observe()` returns something other than a number for a goal's metric,
  `goals_without_data` says so, instead of that no workflow reported it.
- The controller's `take_usage()` is collected even when `decide()` fails or
  times out, as the scheduling policy's already was: an agentic controller's
  tokens are spent whether or not its decision came back.
- `docs/reference.md` still described `CampaignBudget.capacity` as required.
- A campaign whose workflow types ask for GPUs through `resources` rather than
  `cost_rate` is recognised as a GPU campaign again, so `obs["load"]
  ["utilization"]` reports each node's GPU percent beside its CPU percent. The
  check read `cost_rate` alone, and no campaign declares one.
- `WorkflowQueue.remove_by_type` (and so `PolicyResult.cancel_queued`) evicted
  almost the whole queue when given a negative count: it sliced as
  `targets[:count]`, so `-1` meant "all but the last" and removed 4 of 5 queued
  requests. A controller computing something like `wanted - have` and getting a
  negative number would silently wipe its own queue. A count of 0 or less now
  evicts nothing. Found while adding the first test coverage this path has ever
  had.
- `WorkflowQueue.entries()` promised the priority a request has "now (aging
  included)" but never applied aging, so a NORMAL request past
  `age_threshold_s` was still reported as NORMAL -- unlike `pop()`, `peek()` and
  `candidates()`, which all age first.
- `aucam-report emit --metrics` refuses anything but a JSON object. A list such as
  `["ab"]` was sent as the metric `a` with the value `b`.
- A workflow that reports no spending and has no charge rate is no longer charged from
  its node's CPU percentage when telemetry is on. That figure leaves out the number of
  cores, and it kept the type from being set aside as one that cannot be charged.
- With telemetry on, a workflow type whose tasks started is no longer set aside as
  broken after two short failed runs without a report.
- `aucam_client` and `aucam-report` no longer lose a signal that AuCaM sends through Redis
  while the program is reading the one before it.

## [0.2.0] 2026-12-16

### Added

- AuCaM is on PyPI: `pip install aucam`.
- `CampaignDecision.FINISH`: end a running workflow because it is **done** —
  its result is good enough and more time would not improve it. The workflow
  is stopped exactly as `CANCEL` stops it, but counted as a completion
  (`returncode 0`), so the campaign's cancel counters and a bandit's reward do
  not read a success as a failure. `WorkflowResult.finished` says it happened.
- `PolicyResult.reasons`: why a workflow in `decisions` is being stopped, by
  workflow id. It reaches the log (`[WORKFLOW-x] FINISH (policy): …`) and
  `WorkflowResult.reason`, for `FINISH` and `CANCEL` alike, so a controller
  need not keep its own record of what it decided and why.
- `CampaignOutcome.finished` and `CampaignController.finished`: of the
  completions, how many were ended with `FINISH`, per workflow type. The
  campaign summary's by-type line says so — `3 ok (2 finished early)` — so a
  campaign that stops runs on quality rather than on failure reads correctly.

### Removed

- The `[adr]` extra: PyPI accepts no dependency given as a URL. For
  `ADRController` and `ADRSchedulingPolicy`, install radical.adr with
  `pip install git+https://github.com/radical-cybertools/radical.adr.git`.

### Fixed

- `CampaignManager.run()` on a host's main thread no longer loses handlers the
  host set with `signal.signal()`: SIGHUP, SIGTERM and SIGINT are as they were
  when it returns. Only handlers set on the event loop used to be put back;
  the others were left at the system default, so a SIGTERM after a campaign
  killed the host without its cleanup.
- `CampaignManager(install_signal_handlers=False)` now also leaves the host's
  handlers in force *during* the run. AsyncFlow's engine took the signals
  over, so a SIGTERM shut the engine down under the campaign, which ended as
  `campaign_idle`, and the host was never told. A host that passes `False` and
  has no handler gets the system default, as for any other code.

## [0.1.0] 2026-12-02

No public names, parameters or fields were removed or renamed; everything new
has a default. The behaviour changes below can still affect existing code.

### Added

- `CampaignSpec.summary_path`: where to write the end-of-campaign summary (a
  directory gets `<campaign>_summary.txt`; `None`, the default, writes
  nothing). The summary has until now been a log line only, and a log line
  can be lost — under Dragon a workflow that reconfigures root logging takes
  AuCaM's own records with it, and the exit reason is gone for the whole run.
  Writing it is best-effort: a campaign that did its work is not failed by a
  full disk at the very end, so a problem there is a warning.
- `format_campaign_summary(outcome)`: the same block of text, from the
  `CampaignOutcome` that `run()` returns, so a campaign can print it, add
  sections of its own, or keep it beside its results. It carries what a log
  line holds plus the per-type breakdown, the goals, the spend, and the
  problems worth seeing — failures, goals without data, and report issues.
  A controller summary that groups its numbers (`{"impress": {"n": 3, …}}`)
  is unfolded one level, so no row holds a dict's repr. The example
  campaigns all take `--summary` (default: the working directory), and
  `impress_campaign` now logs this text instead of a view of its own, so its
  console output and its summary file cannot drift apart.

- `WorkflowConfig.max_start_wait_s` (default `None`, off): auto-cancel a
  workflow that was launched but never started within this many seconds.
  Only a command-line workflow can be in that state; a Python block runs
  inside AuCaM and starts at once.
- `CampaignSpec.max_consecutive_failures` (default `None`, off): end the
  campaign after this many failed workflows in a row, with the new exit
  reason `consecutive_failures`. A completed workflow resets the count.
  Such a campaign did not finish on its own, so its checkpoint resumes
  like an interrupted one.
- A warning at startup when a workflow type's `spending_limit` is more than
  the campaign's `budget.spending` in the same dimension: such a run never
  fits, and the campaign ends with `spending_limit` almost at once.
- `CampaignSpec.learn_from_last_run` (default `False`): after a run with the
  same name and `checkpoint_dir` finished on its own, whether the next run
  starts with what it learned (see "Checkpoints" below).
- `RhapsodyRedisBackend.close()`, `WorkflowQueue.entries()`,
  `WorkflowReport.from_dict()`; `write_checkpoint()` also accepts the text
  from `serialize_checkpoint()`.
- `CampaignCheckpoint.finished` and `exit_reason` (last fields).
- `CampaignOutcome.report_issues`, `goals_without_data` and
  `failure_examples` (last fields): reported values AuCaM had to drop or
  replace (workflow type -> field -> count), goal metrics that never had a
  usable value and why, and the first error per workflow type. They are also
  in the `SUMMARY` log line. A workflow that misreports, a goal that cannot
  be reached, or a run that failed are visible in a campaign's own summary
  instead of only in the log, which a batch job's user may never read.
- The SUMMARY log line also shows `cycle_errors=`, `hook_errors=`,
  `finish_errors=` and `unknown_dropped=` (before `spent=`).
- The `[adr]` extra installs radical.adr from
  https://github.com/radical-cybertools/radical.adr.

### Changed

- **The packages are imported as `aucam` and `aucam_client`**, not
  `src.aucam` and `src.aucam_client`. They still live under `src/`, which is
  now a source directory rather than a package of its own, so a project with
  its own `src/` no longer collides with AuCaM's. For callers: drop the
  `src.` prefix from imports; a script that put the checkout root on
  `sys.path` should point at `<checkout>/src`; `--cov=src` becomes
  `--cov=aucam`. `pytest` works against a checkout without installing, as
  before. Nothing else about the public API changed, and the API snapshot
  records the new annotation paths.
- Everything AuCaM needs from AsyncFlow's telemetry now goes through public
  API: the manager that `start_telemetry()` returns, its `session_id`
  and `emit()` with RHAPSODY's own event classes, and
  `WorkflowEngine.backend.name`. One private read is left -- the raw event
  log, which has no public accessor -- in a single place.

**Specs that are now rejected.**

`CampaignSpec`, `CampaignBudget` and `WorkflowConfig` raise `ValueError` for
values that used to be accepted and then misbehaved:

- duplicate workflow names; a `WorkflowDependency` whose `source` or `target`
  is not a workflow of the spec;
- `policy_interval_s <= 0`; negative `shutdown_timeout_s`, `age_threshold_s`
  or `cancel_grace_s`; `max_queue_depth < 1`; `decide_timeout_s <= 0`;
- `max_concurrent_workflows` or `max_concurrency_per_workflow` that is not
  an integer >= 1; a `spending` limit that is not a finite number >= 0;
- a `WorkflowConfig.env` name that is not a shell variable name (letters,
  digits and `_`, not starting with a digit).

**Behaviour.**

- **Unknown workflow types.** A `LaunchRequest` for a type the campaign does
  not have is dropped with a warning. It used to be held forever, and the
  campaign never went idle.
- **Reports.** AuCaM checks each report where it reads it: a wrong value is
  dropped or fixed with a warning instead of ending the campaign (e.g.
  `metrics` that is not a dict, a non-numeric `cpu_seconds`, `node_id: 42`
  becomes `"42"`, unknown keys in a stored report are ignored).
  `WorkflowResult.final_metrics` shows the cleaned values. A policy cycle
  that still fails is logged and skipped; `CampaignManager.run()` returns an
  outcome instead of raising.
- **Remote data backends.** A workflow that finishes while AuCaM reads its
  report from Redis or Dragon no longer ends the campaign (`KeyError`).
- **Redis data backend.** Reports are stored and read as JSON only. A Python
  workflow's `reporter.emit()` with a `score` or `metrics` that is not JSON
  (NumPy values are converted) raises `TypeError`; a stored value that is not
  a JSON object is ignored with a warning. The backend keeps one connection
  instead of one per call, and accepts IPv6 endpoints (`[::1]:6379`).
- **Command-line workflows.** Names of exported variables built from
  `LaunchRequest` keys use only `A-Z`, `0-9` and `_`: context key `my-key`
  is `CM_CTX_MY_KEY` (such a variable used to be missing).
- **Hooks.** If `controller.on_complete()`, `on_completion`,
  `controller.progress()` or a scheduling policy's `on_outcome()` raises,
  the error is logged and the workflow is still finished: its spending is
  recorded and its dependencies are checked.
- **Spending.** Resources × time is charged for the time a workflow ran: a
  Python block from its start; a command-line workflow with task telemetry
  from its task's start or first report, so time waiting in the backend's
  queue is no longer charged, nor counted against its spending limit or
  `max_wall_time_s`. `WorkflowResult.wall_time_s` is still time since
  launch. Durations use a monotonic clock.
- **Telemetry fallback.** CPU use from AsyncFlow telemetry is split among
  overlapping workflows (as GPU use was) and counts only the workflow's node
  when known, so GPU-only workflows are charged less CPU.
- **Cancels at a limit.** A run that ends on its own before a cancel for
  going over its limit takes effect is no longer `over_budget` /
  `over_resources`, does not raise the next run's limit, and is not counted
  in `budget_cancels` / `resource_cancels`.

**Checkpoints.**

- A campaign that ends on its own (goals, terminate, idle, spending limit)
  marks its final checkpoint finished. The next run with the same name and
  `checkpoint_dir` moves it aside (`<name>.finished-<time>.json`) and starts
  a new run — from scratch by default, or with what the last run learned
  when `learn_from_last_run=True`. It used to restore the finished state.
  A run that was interrupted (signal, crash) still resumes.
- Checkpoints written by earlier versions load as before, and are resumed
  (they do not record whether the run finished; delete one to start fresh).
- Records with fields this version does not know load with a warning; a
  checkpoint from a newer version is moved aside and the run starts fresh.
- A request that was raised to HIGH priority by aging stays HIGH after a
  restore.

### Fixed

- A reported spending amount that was not a number (dropped by
  `clean_report`) left its dimension with no source. For `cpu_hours` /
  `gpu_hours` AuCaM fell back to resources x run time silently; for a
  dimension with no charge rate (`llm_tokens` and other reported-only ones)
  nothing could be charged at all, so a workflow that had reported 900
  tokens was charged none of them. Now the fallback warns, and a dimension
  that cannot be estimated holds the last amount the workflow reported.
- `clean_report` now also cleans `cpus_in_use` / `gpus_in_use`. AuCaM reads
  them to cancel a workflow using more than it was given; a wrong value was
  ignored silently, so that check simply stopped working.
- A program that had already finished was cancelled anyway, and the run
  filed as "cancelled at its limit". When a workflow's last report is the
  one that puts it over a limit, the program has usually exited by the time
  AuCaM reads it, and neither its future nor its exit code shows that yet.
  The controller was told `returncode` -1 for a program that exited 0, the
  campaign counted a cancellation that never happened, and the next run of
  that type had its limit raised by 25 % while the finished run's real cost
  -- the better figure, and the one the sizing mechanism wants -- was
  discarded, because only successful runs teach it. AuCaM now takes a
  workflow at its word when its last report says it has finished
  (`aucam-report done --rc N`, `Reporter().done(rc)`): it neither decides
  nor performs a cancellation for it, and says once, where the run is
  recorded, that it finished over its limit. A report that arrives *after*
  AuCaM asked it to stop is unaffected: stopping because you were asked is
  still a cancellation.
- A cancellation was counted by reason (stale reporter, wall time, spending
  limit, resources) when a policy cycle *decided* it, so one that was never
  carried out -- because the program finished first -- left the campaign's
  counters too high. The reason is now counted where the cancellation
  happens, with the rest of the outcome.
- A workflow's run time was measured from the wrong moment, in three ways
  that together meant a command-line workflow could be charged for a
  backend queue wait, or not charged at all. The run clock now starts at
  the launch -- charging too much beats charging nothing, which would put a
  quiet workflow beyond `max_wall_time_s` and its spending limit for as
  long as it stayed quiet -- and the first evidence of the real start
  corrects it, once:
  - A task event's own time, as before (telemetry).
  - Otherwise the first report's `emitted_at`: the moment the workflow
    emitted it, not the moment AuCaM read it, which is a policy cycle later
    (10 s in the HPC configs) and more again on a remote read. The
    telemetry path already used the event's own time; the report path threw
    the figure away.
  - Only the first such correction counts. A later report says nothing
    about when the program started, so a workflow that reports every few
    seconds would otherwise be charged for its last interval instead of its
    whole run.
  Both are clamped into the window between the launch and now, so a
  workflow's own clock being off cannot move its start outside its run.
  Without telemetry none of this applied at all before: a command-line
  workflow was marked running at launch and no report could correct it.
- The `max_wall_time_s` cancellation warning said `wall=` for a figure that
  is the time the workflow ran, which read as the time since launch when a
  workflow had sat in a queue. It now says `ran=`.
- A goal whose metric never gets a usable value is reported once a few
  workflows have completed (`[GOALS]` warning and `goals_without_data`),
  naming the workflow types that reported it and what they sent. Such a
  campaign used to run to its budget without saying why.

### Internal

- `campaign.py` is split into mixins (`_launching.py`, `_finishing.py`,
  `_accounting.py`, `_cancelling.py`, `_checkpointing.py`) and
  `_campaign_support.py`; `from aucam.campaign import ...` still works.
  The AsyncFlow attributes used without a public API are in `_asyncflow.py`.
- `pyproject.toml` no longer sets ruff `fix = true`: `ruff check .` reports.
