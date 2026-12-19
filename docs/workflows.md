# Workflows

A `WorkflowConfig` describes one workflow type. It needs a `name`, a
`spending_limit`, `resources`, and either `block` (Python) or `launch_cmd` (a
program). All fields are in the [reference](reference.md#workflowconfig).

## Python workflows

An `async def` that runs in AuCaM's own process and event loop, next to the
campaign's other Python workflows. Blocking code stalls all of them, so submit
heavy work as `@flow` tasks and wrap other blocking calls in
`await asyncio.to_thread(...)`.

AuCaM passes these arguments to any function that declares them **by exactly
these names**:

- `reporter` — the workflow's link to AuCaM. The workflow calls `emit()` to
  [send its score and metrics](#reporting), and `poll()` to
  [find out if it should pause or stop](#responding-to-signals);
- `flow` — the AsyncFlow engine. Submit compute steps as `@flow` tasks, so they
  run on the allocation, are cancelled with the workflow and are charged to it;
- `context` — the `context` of this launch request, plus `workflow_id` (this
  instance, e.g. to seed it) and what AuCaM gave it: `spending_limit` and
  `resources`.

```python
async def my_worker(reporter: WorkflowReporter, flow=None, context=None) -> None:
    @flow.function_task
    async def step(i): ...

    for i in range(context.get("n_steps", 10)):
        result = await step(i)
        await reporter.emit(score=result, iteration=i)


WorkflowConfig(
    name="sim",
    block=my_worker,
    spending_limit={"cpu_hours": 6.0},
    resources={"cpus": 8},
)
```

## Command-line workflows

```python
WorkflowConfig(
    name="sim",
    launch_cmd=["./sim", "--fast"],
    spending_limit={"cpu_hours": 6.0},
    task_description={"ranks": 4, "cores_per_rank": 8},  # resources: 32 CPUs
    env={"OMP_NUM_THREADS": "8"},
)
```

The program runs as one task. `task_description` says what the task needs, in the
terms of the backend that runs it: `ranks`, `cores_per_rank` and `gpus_per_rank`
for RADICAL-Pilot, `process_template(s)` for Dragon. AuCaM works out `resources`
from it, here 4 × 8 = 32 CPUs. A program that exits with 0 has succeeded; with
anything else, it has failed.

| Variable the program gets | Value |
|---|---|
| `CM_WORKFLOW_ID`, `CM_CAMPAIGN_ID` | This workflow and its campaign |
| `CM_CTX_<KEY>` | One per entry in the request's `context` |
| `CM_SPENDING_LIMIT_<DIM>`, `CM_RESOURCES_<KEY>` | What AuCaM gave this workflow |
| `CM_DATA_ENDPOINT`, `CM_DATA_BACKEND` | How to reach the data backend |

Keys are upper-cased, with every character outside `A-Z`, `0-9` and `_` replaced
by `_`: `my-key` becomes `CM_CTX_MY_KEY`.

## Reporting

A report has a **score** and optional **metrics**, a dictionary of other values.
Each report replaces the previous one, so include everything every time. A
workflow that never reports still runs, but AuCaM cannot steer it by its results.

=== "Python"

    ```python
    await reporter.emit(
        score=result.energy,
        metrics={"loss": result.loss, "cpu_hours": cpu_hours_so_far},
        iteration=step,
    )
    ```

=== "Command line"

    ```bash
    aucam-report emit --score 0.82 --metric cpu_hours=1.5 --iteration 3
    # ... at the very end:
    aucam-report done --rc $?
    ```

Python programs can also use `from aucam_client import Reporter`. Other
languages can talk to Redis directly; the protocol is in the `aucam_client`
docstring.

Some metric names mean something to AuCaM:

| Metric | Use |
|---|---|
| `cpu_hours`, `gpu_hours`, `llm_tokens`, or anything else the budget limits | What the workflow has spent since it started ([Budgets](budget.md#how-spending-is-measured)) |
| `cpus_in_use`, `gpus_in_use` | Checked against what the workflow was given |
| `node_id` | Matches the workflow to node telemetry |

If one of these has a value that makes no sense, such as text where a number
belongs, AuCaM ignores it, logs a warning and lists it in
`CampaignOutcome.report_issues`. The campaign goes on.

## Responding to signals

Check for signals between steps. CANCEL arrives only if the type has a grace
period (`cancel_grace_s`), PAUSE only with `supports_pause=True`:

=== "Python"

    ```python
    signal = await reporter.poll()
    if signal == CampaignDecision.CANCEL:
        save_state()
        return
    if signal == CampaignDecision.PAUSE:
        save_state()
        if await reporter.wait_for_resume() == CampaignDecision.CANCEL:
            return
    ```

=== "Command line"

    ```bash
    signal=$(aucam-report signal)    # PAUSE, RESUME, CANCEL or nothing
    [ "$signal" = CANCEL ] && { save_state; exit 0; }
    [ "$signal" = PAUSE ] && [ "$(aucam-report wait-resume)" = CANCEL ] && exit 0
    ```

Give a grace period only to workflows that check for CANCEL. Any other workflow
just keeps running, and spending, until the period is over.

## Data backends

Set with `CampaignSpec.data_backend`:

| Backend | Use |
|---|---|
| `LocalDictBackend` (default) | Local runs, in-process. Command-line workflows run but cannot report |
| `RhapsodyRedisBackend` | Redis. Scores and metrics must be JSON values (NumPy is converted) |
| `RadexDragonBackend` | Dragon distributed dictionary, for multi-node HPC runs |

## Dependencies

Run an analysis after every successful simulation:

```python
CampaignSpec(
    ...,
    workflows=[
        WorkflowConfig(name="sim", block=sim, ...),
        WorkflowConfig(name="analysis", block=analysis, launch_on_start=False, ...),
    ],
    dependencies=[
        WorkflowDependency(
            source="sim",
            target="analysis",
            condition=lambda r: r.returncode == 0,  # the default
        )
    ],
)
```

Each `sim` that passes the condition adds one `analysis` to the queue. Set
`launch_on_start=False` on the target, or one `analysis` also starts right away.
For anything more complex, such as waiting for several workflows, launch from the
[controller](controller.md).
