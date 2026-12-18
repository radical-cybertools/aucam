# Running campaigns

```python
async def main() -> None:
    cm = CampaignManager()
    spec = first_spec()
    while spec is not None:
        outcome = await cm.run(spec)
        print(outcome.exit_reason, outcome.goal_reached, outcome.spent, outcome.summary)
        spec = next_spec(outcome)  # e.g. drop types that never completed
```

- One `run()` at a time; a second call meanwhile raises `RuntimeError`.
- `cm.stop()` ends the running campaign gracefully.
- Without `backend=`, each campaign starts and stops a local backend. With
  `CampaignManager(backend=...)`, AuCaM uses yours (e.g. Dragon) and leaves it
  running.

## How a campaign ends

| `exit_reason` | When |
|---|---|
| `goals_satisfied` | The goal is reached |
| `controller_terminate` | The controller returned `terminate=True` with the goal not reached |
| `spending_limit` | The budget is used up, or no queued request fits what is left |
| `campaign_idle` | Nothing queued or running for `idle_exit_s`. Set it to `None` for a controller that waits on purpose |
| `consecutive_failures` | `max_consecutive_failures` workflows failed in a row (off by default) |
| `signal` | SIGTERM, SIGINT or `cm.stop()` |

AuCaM then clears the queue, cancels the running workflows, writes a final
checkpoint and returns the outcome.

On SIGTERM and SIGINT, AuCaM shuts the campaign down. A host application that
handles these signals itself passes
`CampaignManager(install_signal_handlers=False)` and calls `stop()`.

## The summary file

Set `CampaignSpec.summary_path` to a directory or a file to keep a readable
summary: counts per type, goals, spending, failures with their first error, and
reports AuCaM had to drop. Do this on a cluster, because under Dragon a workflow
that reconfigures logging can lose AuCaM's own log lines.
`format_campaign_summary(outcome)` returns the same text.

## Cancelling gracefully

With `cancel_grace_s` (on a workflow type, or on the spec for all types), AuCaM
first sends CANCEL so the workflow can save its state, and stops it by force only
if it is still running when the period ends. It applies to every cancel: by the
controller, at a limit, or at shutdown. Workflows must
[check for the signal](workflows.md#responding-to-signals).

## Checkpoint and restart

Set `checkpoint_dir` and AuCaM saves the campaign after every policy cycle. Start
it again with the same spec and directory:

- **After an interruption** (signal, crash), it continues: queue, counters,
  spending, goals and everything learned.
    - A command-line workflow that reports through Redis or Dragon may still be
      running. AuCaM adopts it and follows its reports until
      `aucam-report done`. If no report arrives within `stale_timeout_s`
      (by default 60 s or three policy cycles, whichever is longer), AuCaM
      assumes it died and runs it again. It can stop an adopted program only by
      sending CANCEL.
    - Any other workflow died with AuCaM. It is charged for what it had spent,
      and runs again from the start.
- **After it finished on its own**, the old checkpoint is moved aside and a new
  run starts. With `learn_from_last_run=True`, the new run keeps the learned
  costs and the scheduling policy's state.

## On a cluster

Copy
[`campaigns/hpc_campaign`](https://github.com/radical-cybertools/aucam/tree/devel/campaigns/hpc_campaign):
it has the Dragon set-up, YAML configuration, telemetry and a SLURM script. Its
README covers NCSA Delta.

## Troubleshooting

| Symptom | Cause |
|---|---|
| The workflow never gets a reporter | The function must have a parameter named `reporter` |
| A command-line workflow's reports never arrive | It needs the Redis or Dragon [data backend](workflows.md#data-backends) |
| A dependency target starts immediately | Set `launch_on_start=False` on it |
| The campaign ends with `campaign_idle` too early | Raise `idle_exit_s`, or set it to `None` |
| It ends with `spending_limit` right after it starts | A type's `spending_limit` is more than the campaign's, so no run fits |
| Every run fails and is launched again | Set `max_consecutive_failures`; the first error per type is in `CampaignOutcome.failure_examples` |
| PAUSE has no effect | Set `supports_pause=True`, and have the workflow call `poll()` |
| Every cancel takes `cancel_grace_s` | The workflow does not check for CANCEL; set its `cancel_grace_s` to 0 |
| `llm_tokens` stays 0 | The workflow must report it |
