# Known gaps and planned work

What is not implemented yet, for anyone working on the code: the parts of the
target design that the code does not do yet (with how they should work), and
other known problems. The [architecture overview](architecture-overview.md)
describes the current design and the reasons for it. Remove an entry when it is
done.

## Status

Work in priority order; within a level, top to bottom. "Needs" names an item
that must land first.

- **1 — first:** problems that can break a campaign or let it overspend, and
  items that unblock others.
- **2 — the vision:** AI steering a campaign and the budget as a decision input.
- **3 — robustness:** long campaigns on HPC.
- **4 — later:** when a real campaign needs it.
- **External:** raise with the AsyncFlow / RHAPSODY teams; not scheduled here.

| Priority | ID | Item | Status | Needs |
|---|---|---|---|---|
| 4 | U1 | Change a running workflow's allocation | Not started (decided: not for now) | |
| 4 | U7 | Elastic workflows: start with less when the budget is short | Not started | |
| 4 | H1 | On-completion hooks can enqueue requests | Not started | |
| External | X1 | More accurate task data in AsyncFlow telemetry | Open | |
| External | X2 | RHAPSODY concurrent backend does not kill cancelled programs | Open | |
| External | X3 | Reattach to running tasks after a restart | Open | |
| External | X4 | Redis data backend with a password | Open | RHAPSODY readiness check with `AUTH` |
| External | X5 | A public accessor for RHAPSODY's event log | Open | |

---

## Per-workflow allocations (U1, U7)

Each workflow gets an allocation when it starts — a spending limit and the CPUs and
GPUs it may use at once (`Allocation`) — sized by `SchedulingPolicy.size()`
from the controller's amount (`LaunchRequest.spending_limit` / `resources`),
the type's starting values and what AuCaM learned, passed to the workflow and enforced by AuCaM. Current behaviour:
[budgets and spending](budget.md) §4 and the developer guide, "How much each workflow gets".

- **U1 — change a running workflow's allocation.** An allocation is fixed at
  launch. Plan: a controller decision, e.g.
  `PolicyResult.extend_allocations={wf_id: {"cpu_hours": 2.0}}`, that raises
  (or lowers) a running workflow's limit, with the in-flight amount updated in the
  ledger and the new limit sent to the workflow as a message
  (`PolicyResult.messages` / `reporter.messages()`, which exist now).
  Enables "start small, give more to the promising" (successive halving).
  Unlike U7, which sizes a workflow at launch, U1 changes it after launch;
  both need workflows that read their limit and adapt.
- **U7 — elastic workflows.** AuCaM gives a workflow its full amount or
  nothing: if the amount does not fit the remaining budget or the free
  capacity, the request waits, or is dropped once nothing else runs. Some
  workflows can do useful work with less — an LLM agent with a token budget,
  adaptive sampling, an optimizer that stops when its limit is reached — and
  for them a smaller amount near the end of a campaign is better than none.
  Plan: a type-level minimum, e.g. `WorkflowConfig(elastic={"cpu_hours": 0.5})`,
  below which the workflow is not worth starting. The upper amount is what
  `size()` gives today; if it does not fit, the workflow gets what is left,
  down to that minimum, and sizes its work to the amount it receives. A
  controller's explicit amount is used as given and never reduced. U7 decides
  the amount at launch; U1 changes it while the workflow runs, and the two
  combine: start small when the budget is short, give more later. An earlier
  version had ranges (`bounds`) for this; they were removed because no
  campaign needed them and they made sizing harder to follow. Revisit when a real campaign has such a workflow.

## Other planned features

- **H1 — hooks.** Let `WorkflowConfig.on_completion` hooks enqueue requests.

## Known problems

- **X1 — radical.asyncflow telemetry.** AuCaM needs AsyncFlow's task events
  to carry more accurate data: each task's requested resources or actual
  spending (for per-task charging), and the program's exit code (for
  `returncode`). Still missing in radical.asyncflow 0.7.0 (checked
  2026-11-11); today it comes from a local, temporary change to
  radical.asyncflow, which is being reworked. With a released version,
  workflows are charged only when they finish, a failed command-line workflow
  gets `returncode` 1, the CPUs and GPUs a workflow uses at once can only come from
  its own reports, and the tests that need this data skip.
- **X2 — RHAPSODY concurrent backend.** Still open in rhapsody-py 0.7.0
  (checked 2026-11-11, first seen in 0.5.0):
  `ConcurrentExecutionBackend.cancel_task()` cancels the asyncio task waiting
  on the subprocess but never kills the subprocess, so a cancelled `sleep`
  keeps running, even after `shutdown()`. On this backend (the default for
  local runs), cancelling a command-line workflow marks it cancelled while its
  program keeps running. A program that checks for CANCEL
  (`aucam-report signal`) and has a grace period (`cancel_grace_s`) stops
  itself; one that does not keeps running.
  Needs a fix in RHAPSODY: terminate the process (group) on cancel.
- **X3 — reattach after a restart.** A restarted AuCaM adopts command-line
  workflows that report through Redis or Dragon by following their reports
  (R1), but has no handle to their tasks: it cannot force-cancel them, charge
  them per task or get an exit code except from their `done` report. Python
  workflows run inside AuCaM and always die with it. Needs asyncflow /
  RHAPSODY to look up a running task by id (e.g. on a Dragon runtime that
  outlives AuCaM). Related: AuCaM saves no "paused" state — a workflow that was
  paused is adopted or re-run as running.
- **X4 — Redis with a password.** AuCaM uses the Redis server the way
  RHAPSODY starts it, without a password. rhapsody-py 0.7.0's
  `RedisDataBackend` checks that a server is ready with a `PING` sent without
  `AUTH`, so a server started with `--requirepass` (through `extra_args`)
  never answers `+PONG` and startup times out. Until then, the server's
  network access is set through RHAPSODY's options, e.g.
  `extra_args: ["--bind", "127.0.0.1", "<internal address>"]` (the readiness
  `PING` goes to `hosts`, `localhost` by default). Once RHAPSODY supports a
  password, AuCaM would need:
  - `RhapsodyRedisBackend` to take the password (from RHAPSODY's endpoint or
    a parameter) and pass it to its shared redis-py client;
  - a way to hand it to command-line workflows that is not the `bash -c
    'export …'` line (visible in `ps`): e.g. a file readable only by the user,
    named in `CM_DATA_PASSWORD_FILE`, or the task's environment if AsyncFlow
    can pass one; `aucam_client` reading it;
  - tests with fakeredis started with a password, and a run on Delta.

### X5 — a public accessor for RHAPSODY's event log

AuCaM charges a workflow task by task from the telemetry events AsyncFlow
and RHAPSODY produce (what a task asked for, and when it started and
ended). Everything else AuCaM needs from telemetry it now takes through
public API — the manager that `WorkflowEngine.start_telemetry()` returns,
`TelemetryManager.session_id`, `TelemetryManager.emit()` with RHAPSODY's own
event classes, and `WorkflowEngine.backend.name` — but there is no public
way to read the events themselves. `TelemetryManager._event_log` holds them;
`TelemetryReader` serves OTel metrics and traces, which are a different
shape and do not carry the fields AuCaM charges from.

So `src/aucam/_asyncflow.py` reads that one private attribute, in a single
accessor that returns an empty list if it disappears: a RHAPSODY release
that renames it costs AuCaM its per-task charging (it falls back to
resources × run time), not a crash.

What would close this, from RHAPSODY's side — any one of:

- a public read-only view of the event log, e.g. `TelemetryManager.events`
  or `read_events()`, returning the events in order;
- or a subscription: `TelemetrySubscriber` exists, so a documented way to
  receive events as they are emitted would serve AuCaM better than polling
  a list;
- or the fields AuCaM needs (a task's requested resources, its start and
  end) as attributes on the OTel spans `read_traces()` already returns,
  which would let AuCaM drop the raw events altogether.

Checked against radical.asyncflow 0.7 / rhapsody 0.7.
