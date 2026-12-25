# Workflows

A `WorkflowConfig` describes one workflow type. It needs a `name`, a
`workflow` (the function to run) and a `spending_limit`. All fields are in the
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
task can name the one it runs on, with `backend=` in its decorator. The name is the
one you gave the backend, as in `DragonExecutionBackend(name="compute")`.

**A task without `backend=` runs on the default backend: the first one in the list
you gave `WorkflowEngine.create()`.** So put the backend that most tasks need first.

List the names your tasks use in `backends`:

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

## What to know about AsyncFlow

- **Do slow work in tasks.** The workflow function itself runs in the same event
  loop as AuCaM. A long calculation or `time.sleep()` directly in it stops the whole
  campaign until it ends; in a task it does not.
- **Independent tasks run at the same time**, unless you await each one before
  you start the next. Start them all, then use `asyncio.gather()`:

    ```python
    results = await asyncio.gather(*(step(i) for i in range(10)))
    ```

- **A task can take another task's future as an argument**, as in
  `await fit(prepare())`. AsyncFlow waits for it and passes on the result. This does
  not work inside a list or dictionary: use `asyncio.gather()` first, and pass the
  results.
- **An executable task needs results, not futures.** Its function runs right away to
  build the command, so await what the command contains first.
- **By default, a program is not run by a shell.** For pipes, `&&` or `$VAR`, return
  `shlex.join(["bash", "-c", "..."])`.
- **`task_description` depends on the backend.** For example, `process_templates` is
  for Dragon only.
- **On Dragon, a function task with a `process_template` or `process_templates`
  returns exit codes**, not what the function returns. Write its results to a file or
  a data store.
- **Do not call `flow.shutdown()` in a workflow.** It ends the campaign, and every
  other workflow in it.

AsyncFlow's documentation has more on
[dependencies](https://radical-cybertools.github.io/radical.asyncflow/dependencies/),
[backends](https://radical-cybertools.github.io/radical.asyncflow/exec_backends/) and
[good practice](https://radical-cybertools.github.io/radical.asyncflow/best_practice/).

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

`task_description` goes to the backend that runs the task. `resources` is the
allocation: what AuCaM gives the workflow and passes in `context["resources"]`,
what the workflow sizes its tasks to, and what AuCaM charges by when the
workflow reports nothing. The backend places the tasks and decides what its
nodes hold. A program that exits
with anything but 0 fails its task, and with it the workflow. Its
`WorkflowResult.returncode` is then 1. To get the program's own exit code there, pass
it on:

```python
    task = run()
    try:
        await task
    except Exception as exc:
        raise subprocess.CalledProcessError(task.task["exit_code"], "sim") from exc
```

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

Each `sim` that passes the condition adds one `analysis` to the queue, with `NORMAL`
priority. Set `launch_on_start=False` on the target, or one `analysis` also starts
right away.

To choose the priority, pass on a result or wait for several workflows, launch the
follow-up from the [controller](controller.md#launching-follow-up-work) instead.

### Chaining steps in one workflow

If two steps always belong together, make them one workflow. AsyncFlow then handles
the dependency: a block that is given another block's future
[waits for it](https://radical-cybertools.github.io/radical.asyncflow/composite_workflow/#example-blocks-with-dependency)
and gets its result.

```python
async def sim_then_analysis(flow, reporter: WorkflowReporter, context: dict) -> None:
    @flow.block
    async def sim_block():
        return await simulate(flow, context["seed"])

    @flow.block
    async def analysis_block(energy):
        return await analyse(flow, energy)

    score = await analysis_block(sim_block())
    await reporter.emit(score=score)
```

`simulate()` and `analyse()` are functions of yours that run the tasks of each step.
A block can wait for several others: `analysis_block(sim_block(1), sim_block(2))`. If
a step is a single task, you do not need blocks: pass the task's future.

AuCaM sees one workflow, and so one request, one priority and one budget:

| | Separate workflows | One chained workflow |
|---|---|---|
| Priority, spending limit | One for each step | One for the whole chain |
| The next step starts | When the scheduler picks it | As soon as the step before succeeds |
| `resources` | What each step needs | The most the chain uses at once, held until it ends |
| Reported spending | Each step's own | The total of all steps so far |
| A step fails | Only that workflow fails | The whole chain fails |
| After a restart | Finished steps are kept | The chain starts again |

Chain steps that are short, or that need the same resources. Keep them separate if one
needs GPUs and the other does not, or if the next step can wait or may not be needed.
[`chained_workflows.py`](https://github.com/radical-cybertools/aucam/blob/devel/campaigns/demo_campaign/chained_workflows.py)
runs both.
