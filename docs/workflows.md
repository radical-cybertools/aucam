# Workflows

A `WorkflowConfig` describes one workflow type. It needs a `name`, a
`workflow` (the function to run), a `spending_limit` and `resources`. All fields are in the
[reference](reference.md#workflowconfig).

## Writing a workflow

Every workflow is one
[AsyncFlow](https://radical-cybertools.github.io/radical.asyncflow/) block: an
async function that submits its work as tasks on the engine it gets as `flow`.

AuCaM passes these arguments to any function that declares them **by exactly
these names**:

- `flow` (required) — the AsyncFlow engine. Submit compute steps as `@flow` tasks,
  so they run on the allocation, are cancelled with the workflow and are charged
  to it. AuCaM cannot check that you do;
- `reporter` — the workflow's link to AuCaM. The workflow calls `emit()` to
  [send its score and metrics](#reporting), and `poll()` to
  [find out if it should pause or stop](#responding-to-signals);
- `context` — the `context` of this launch request, plus `workflow_id` (this
  instance, e.g. to seed it), what AuCaM gave it (`spending_limit` and
  `resources`), and `cm_env` (for [programs](#running-a-program)).

```python
async def my_worker(flow, reporter: WorkflowReporter, context: dict) -> None:
    @flow.function_task
    async def step(i): ...

    for i in range(context.get("n_steps", 10)):
        result = await step(i)
        await reporter.emit(score=result, iteration=i)


WorkflowConfig(
    name="sim",
    workflow=my_worker,
    spending_limit={"cpu_hours": 6.0},
    resources={"cpus": 8},
)
```

A function you have already decorated with `@flow.block` works too.

## Choosing a backend

If the engine has [several backends](running.md#the-engine-and-its-backends), a
task can name the one it runs on. It is the `name` you gave the
backend, as in `DragonExecutionBackend(name="compute")`. List those names in
`backends`:

```python
async def train(flow, reporter) -> None:
    @flow.function_task(backend="local")
    async def prepare(): ...

    @flow.function_task(backend="compute")
    async def fit(data): ...

    await reporter.emit(score=await fit(prepare()))


WorkflowConfig(name="train", workflow=train, backends=["compute", "local"], ...)
```

AuCaM checks the names before the campaign starts. Without `backends`, a missing
one shows only when a workflow asks for it and fails.

## Running a program

Wrap the program in a workflow that runs it as an executable task:

```python
import shlex


async def sim(flow, context: dict) -> None:
    env = {**context["cm_env"], "OMP_NUM_THREADS": "8"}

    @flow.executable_task
    async def run():
        settings = [f"{k}={v}" for k, v in env.items()]
        return shlex.join(["env", *settings, "./sim", "--seed", str(context["seed"])])

    await run(task_description={"process_templates": [(4, {})]})  # Dragon: 4 ranks


WorkflowConfig(
    name="sim",
    workflow=sim,
    spending_limit={"cpu_hours": 6.0},
    resources={"cpus": 32},  # 4 ranks × 8 CPUs
)
```

`task_description` goes to the backend that runs the task. `resources` tells AuCaM
how many CPUs and GPUs the workflow holds, so it must match. A program that exits
with anything but 0 fails its task, and with it the workflow.

`context["cm_env"]` has the variables a program needs to
[report](#reporting) as this workflow. Leave it out if it does not report.

| Variable | Value |
|---|---|
| `CM_WORKFLOW_ID`, `CM_CAMPAIGN_ID` | This workflow and its campaign |
| `CM_SPENDING_LIMIT_<DIM>`, `CM_RESOURCES_<KEY>` | What AuCaM gave this workflow |
| `CM_DATA_ENDPOINT`, `CM_DATA_BACKEND` | How to reach the data backend |

## Reporting

A report has a **score** and optional **metrics**, a dictionary of other values.
Each report replaces the previous one, so include everything every time. A
workflow that never reports still runs, but AuCaM cannot steer it by its results.

A program reports with `aucam-report`, which comes with AuCaM. It
sends each report through the campaign's data backend, Redis or Dragon, using
the variables in `context["cm_env"]`.

=== "Python"

    ```python
    await reporter.emit(
        score=result.energy,
        metrics={"loss": result.loss, "cpu_hours": cpu_hours_so_far},
        iteration=step,
    )
    ```

=== "Program"

    ```bash
    aucam-report emit --score 0.82 --metric cpu_hours=1.5 --iteration 3
    # ... at the very end:
    aucam-report done --rc $?
    ```

Python programs can also use `from aucam_client import Reporter`. Other
languages can talk to Redis directly; the protocol is in the `aucam_client`
docstring.

Most metrics are yours, for goals and for your controller. AuCaM itself uses these:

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

=== "Program"

    ```bash
    signal=$(aucam-report signal)    # PAUSE, RESUME, CANCEL or nothing
    [ "$signal" = CANCEL ] && { save_state; exit 0; }
    [ "$signal" = PAUSE ] && [ "$(aucam-report wait-resume)" = CANCEL ] && exit 0
    ```

Give a grace period only to workflows that check for CANCEL. When the period is
over, or if there is none, AuCaM stops the workflow at once, without warning, and
any work it has not saved is lost.

## Data backends

Set with `CampaignSpec.data_backend`:

| Backend | Use |
|---|---|
| `LocalDictBackend` (default) | Local runs, in-process. Programs run but cannot report |
| `RhapsodyRedisBackend` | Redis. Scores and metrics must be JSON values (NumPy is converted) |
| `RadexDragonBackend` | Dragon distributed dictionary, for multi-node HPC runs |

## Dependencies

Run an analysis after every successful simulation:

```python
CampaignSpec(
    ...,
    workflows=[
        WorkflowConfig(name="sim", workflow=sim, ...),
        WorkflowConfig(name="analysis", workflow=analysis, launch_on_start=False, ...),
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
