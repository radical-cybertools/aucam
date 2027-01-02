# Running campaigns

`CampaignManager.run()` runs one campaign and returns its
[outcome](reference.md#campaignoutcome):

```python
from radical.asyncflow import WorkflowEngine
from rhapsody.backends import ConcurrentExecutionBackend, DragonExecutionBackend

compute = await DragonExecutionBackend(name="compute")
local = await ConcurrentExecutionBackend(name="local")

flow = await WorkflowEngine.create(backend=[compute, local])
try:
    cm = CampaignManager(flow)
    outcome = await cm.run(spec)
finally:
    await flow.shutdown()
print(outcome.exit_reason, outcome.goal_reached, outcome.spent)
```

To run several campaigns, call `run()` again: read one outcome, then decide what
the next campaign should do. A manager runs one campaign at a time.

## The engine and its backends

AuCaM does not run anything itself. You create an engine, pass it to
`CampaignManager`, and the engine decides where tasks run. AuCaM is agnostic
about which engine that is: it imports no engine package, and asks only for two
methods — one to register a callable as a unit of work, and one to declare a task
on a named backend. An engine missing either is refused before the campaign
starts:

```
CampaignManager needs an engine with block and function_task;
MyEngine has no function_task
```

Telemetry, shutdown state and the task event log are used when the engine offers
them and done without when it does not — a campaign on an engine with no
telemetry runs without task counts rather than failing. Every call AuCaM makes on
an engine is in one module, `aucam/_asyncflow.py`.

[AsyncFlow](https://radical-cybertools.github.io/radical.asyncflow/) is the engine
AuCaM runs on, and the rest of this page is about it. Its unit of work is a
*block*, which is what AuCaM wraps each workflow in, and its backends decide where
tasks run: on this machine with `ConcurrentExecutionBackend`, on a cluster with
`DragonExecutionBackend`, or on several at once. Create it in the same coroutine
that calls `run()`. AuCaM leaves it running when the campaign ends, so you can use
it again; shut it down yourself.

With [several backends](https://radical-cybertools.github.io/radical.asyncflow/multi_backend/),
give each a unique `name` when you create it, such as `"compute"` and `"local"`
above. Three things follow from that:

- **The names are not checked.** Of two backends with the same name, AsyncFlow
  keeps only the last.
- **The first in the list is the default.** It gets every task whose decorator has
  no `backend=`.
- **A type names the backends it needs**, in
  [`WorkflowConfig.backends`](workflows.md#choosing-a-backend). If the engine
  lacks one, `run()` raises `ValueError` before anything starts:

    ```
    workflow 'train': Unknown backend 'compute': the engine's backends are 'local'
    ```

## How a campaign ends

`outcome.exit_reason` says why it ended:

| `exit_reason` | The campaign ended because |
|---|---|
| `goals_satisfied` | It reached its goal |
| `controller_terminate` | The controller stopped it before the goal was reached |
| `spending_limit` | The budget is used up, or too little is left for any queued workflow |
| `campaign_idle` | Nothing was queued or running for `idle_exit_s`. Requests still held by a [dependency](workflows.md#dependencies) do not count, and the log names them |
| `consecutive_failures` | `max_consecutive_failures` workflows failed in a row (off by default) |
| `engine_shutdown` | The AsyncFlow engine was shut down while the campaign ran |
| `signal` | It was told to stop: by `cm.stop()`, Ctrl+C, or SIGTERM, which a cluster sends before it ends a job |
| `goal_type_quarantined` | The goal needs a type that was [set aside](#when-a-type-is-set-aside), so nothing can reach it |

AuCaM then stops what is still running, saves a final checkpoint if checkpoints
are on, and returns the outcome. A signal that arrives while this is under way does
not cut it short or change the `exit_reason`. It takes about `shutdown_timeout_s`
at most.

If AuCaM runs inside a program that handles SIGINT and SIGTERM itself, use
`CampaignManager(flow, install_signal_handlers=False)` and call `cm.stop()` from
that program. Creating the engine installs handlers that shut it down, so set
yours after it, with `loop.add_signal_handler()`, which replaces them.

## A type that keeps failing

A type whose workflows keep failing waits before AuCaM launches it again: not
after its first failure in a row, then 1, 2, 4 … seconds after the launch of the
run that failed, up to `max_relaunch_wait_s` (60). Workflows that run longer than
the wait are not held up, and neither are other types. Its requests stay in the
queue, so the campaign is not idle, and one success ends the wait. Set
`max_relaunch_wait_s=0` to launch again at once, and `max_consecutive_failures` to
end the campaign instead.

## When a type is set aside

AuCaM stops launching a workflow type, and the campaign carries on with the
rest, in two cases:

- **It keeps failing before it does anything.** Two runs in a row that end
  quickly with no report, no metrics and no task of their own: a bad backend
  name, a wrong signature, a missing import. A run that reported, or whose tasks
  started, did real work, so a poor result counts as the science failing, not the
  type being broken. Task starts are seen in telemetry; without it, only a report shows
  that a short failed run did any work.
- **There is no way to charge it.** It completed a run that AuCaM cannot charge for
  something the campaign limits. The type's own `spending_limit` says what it is
  expected to spend: each dimension it names, and the campaign limits, must be
  reported by its workflows or covered by a [charge rate](budget.md#how-spending-is-measured).
  An agent with a limit in `llm_tokens` that reports no `llm_tokens`, or reports them
  under another name, is set aside. A workflow that used none reports 0. A type with
  no rate at all that reports no spending is set aside too. Its runs would go on
  against a limit that never moves.

The log says so at `ERROR`, with how many queued requests were dropped with it:

```
[CM] my_campaign: workflow type 'sim' set aside (2 runs failed without
producing anything); 5 queued request(s) dropped. The campaign continues
without it.
```

Afterwards `outcome.quarantined` maps each type that was set aside to the reason,
`outcome.quarantine_dropped` counts the requests dropped with them, and
`outcome.stranded` names the types that can never run because every source of
their dependency was set aside. `outcome.uncharged` names, for each type, what AuCaM
could not charge it for. `outcome.spent` leaves that out.

Two cases end differently. If the goal needs that type, nothing can reach the
goal, so the campaign ends with `goal_type_quarantined`. If it is the only type
left, it is not set aside -- there would be nothing to run -- and AuCaM says so
in the log instead; `max_consecutive_failures` is the setting for a campaign
whose only type keeps failing.

A restart gives every type another chance: what was set aside is not written to
the checkpoint.

## The summary file

Set `CampaignSpec.summary_path` to a file or a directory, and AuCaM writes a
readable summary there when the campaign ends: how many workflows ran, goals,
spending, why the controller stopped workflows, and what went wrong, including the
types that were set aside. This is the easiest way to see what happened in a
cluster job. `format_campaign_summary(outcome)` returns the same text.

## Cancelling gracefully

By default, a cancelled workflow is stopped at once. To give it time to save its
work, set `cancel_grace_s`, for one workflow type or for the whole campaign.
AuCaM then sends CANCEL first, and stops the workflow only if it is still running
after that many seconds. The workflow must
[check for the signal](workflows.md#responding-to-signals).

## Pausing a workflow

`PAUSE` asks a running workflow to stop taking on new work; `RESUME` tells it to
carry on. Set `supports_pause=True` on the type, and the workflow must
[check for the signal](workflows.md#responding-to-signals) — without both, the
signal is ignored and logged.

**What pausing does not do.** A paused workflow keeps its slot in
`max_concurrent_workflows` and keeps the resources it was given: AuCaM does not
reclaim them, because only the workflow knows whether it has really let go of
them. So a type charged from `resources` x run time goes on being charged at the
full rate while it is paused, and the campaign gains no room to start anything
else. **Pausing stops work, not spending.** To free a slot and its budget, cancel
the workflow and launch another.

**Use it to hold work while something is decided** — while a model is swapped,
while an operator looks at a result, while a shared filesystem comes back — and
then resume. For anything where the point is to spend the budget on something
better, cancel instead.

Two settings decide what happens if the workflow does not answer:

- `pause_timeout_s` cancels a workflow that has not picked the signal up in that
  many seconds. A workflow only sees a signal between its own steps, so this has
  to be longer than a step — much longer on a cluster, where a step can run for
  hours. Set too short, `PAUSE` becomes a cancel. `None`, the default, never
  cancels for this.
- `stale_timeout_s` does not apply while a workflow is paused: it has nothing to
  report, and its clock starts again at `RESUME`.

**A cancel wins.** Once a workflow is being stopped, `PAUSE` and `RESUME` for it
are ignored, and so is one that an unreachable backend made AuCaM hold back. A
data backend keeps one signal per workflow, so a pause sent during a grace period
would overwrite the `CANCEL` the workflow has not read yet: it would wait for a
resume that never comes, and be stopped at the end of the grace period having
saved nothing.

## Checkpoint and restart

Set `CampaignSpec.checkpoint_dir`, and AuCaM saves the campaign after every
policy cycle. To restart it, run the same spec with the same directory. What
happens depends on how the last run ended:

**It was interrupted**, by a signal or a crash. The campaign continues with its
queue, spending, goals and everything it learned. For the workflows that were
running:

- They stopped with AuCaM. They are charged for what they had spent and start
  again from the beginning, with the priority they had.
- The exception is a type with `survives_restart=True`: a program that reports
  through Redis or Dragon and may have kept running. AuCaM follows it again by its
  reports, but cannot stop it by force: a CANCEL reaches it only if it checks for
  signals. If no report arrives for
  `stale_timeout_s` (by default 60 s or three policy cycles, whichever is
  longer), AuCaM assumes it was lost and starts it again. That time counts from the
  restart, however long AuCaM was away. Such a program must end
  with `aucam-report done`, so that AuCaM knows it has finished.
- A program that was [paused](#pausing-a-workflow) stays paused. The controller has
  to send `RESUME`: `obs["paused"]` names the workflows that wait for one. AuCaM
  cannot tell whether such a program still lives. So when nothing else runs, it
  waits ten times the `stale_timeout_s` above for the `RESUME` (10 minutes by
  default), then sends `CANCEL` and starts the program again.

Workflow types that the controller
[added during the run](controller.md#adding-workflow-types) are not in the
checkpoint, because it cannot hold their code. Their requests are kept, and start once
the controller adds the types again. The same goes for programs of such a type that may
still be running: AuCaM follows them from then on.

**It had finished.** A new campaign starts. With `learn_from_last_run=True`, it
keeps what the last one learned: the cost of each type, and what the scheduling
policy knows.

## On a cluster

With Dragon, start your script inside the allocation with `dragon my_campaign.py`,
not with `python`.

Start from a copy of
[`campaigns/hpc_campaign`](https://github.com/radical-cybertools/aucam/tree/devel/campaigns/hpc_campaign).
It has a Dragon set-up, configuration files, telemetry and a SLURM script, and
its README goes through the steps on NCSA Delta.

## Troubleshooting

What goes wrong most often, and the fix:

| Problem | What to do |
|---|---|
| The workflow does not get a reporter | Name the function's parameter exactly `reporter` |
| The log says AuCaM `could not read the reports` | Redis or Dragon does not answer. The campaign goes on with the last values it has, and AuCaM asks again every policy cycle |
| Reports of a program do not arrive | Use the Redis or Dragon [data backend](workflows.md#data-backends), and pass `context["cm_env"]` to the [program](workflows.md#running-a-program) |
| `Unknown backend` | Create the engine with a backend of that name; see [The engine and its backends](#the-engine-and-its-backends) |
| A task runs on the wrong backend | Without `backend=` in its decorator, it runs on the first backend in the engine's list |
| The campaign freezes while a workflow computes | Move the work into a task; see [Writing a workflow](workflows.md#writing-a-workflow) |
| A dependent workflow starts too early | Set `launch_on_start=False` on it |
| The campaign ends with `campaign_idle` too early | Raise `idle_exit_s`, or set it to `None` to never end for this reason |
| The campaign ends with `spending_limit` right away | Lower the workflows' `spending_limit`, or raise the campaign's: one workflow may not be allowed more than the whole campaign |
| Every workflow fails and is launched again | See the errors in `CampaignOutcome.failure_examples`, and set `max_consecutive_failures` to stop early |
| PAUSE has no effect | Set `supports_pause=True`, and call `poll()` in the workflow. A workflow being cancelled ignores it |
| A paused workflow still costs the same | It keeps its resources, so it is still charged for them. [Pausing stops work, not spending](#pausing-a-workflow) |
| Cancelling takes as long as `cancel_grace_s` | Check for CANCEL in the workflow, or set its `cancel_grace_s` to 0 |
| `llm_tokens` stays 0 | Report it from the workflow |
