# Controlling a campaign

The controller decides what to launch, what to stop and when the campaign is
done. AuCaM calls it every policy cycle.

## Built-in rules

No code needed:

```python
CampaignController(
    launch=["sim", "analysis"],  # keep one request of each queued
    goal_type="analysis",
    goal_n=50,  # end after 50 successful analyses
    rules=[
        # cancel a sim whose latest score is poor
        CancelRule("sim", when=lambda r: r.score is not None and r.score < 0.3),
        # cancel a sim that spends 5 GPU-hours without improving its score
        CostCancelRule("sim", max_without_improvement={"gpu_hours": 5.0}, direction="maximize"),
    ],
)
```

## Your own logic

Subclass `CampaignController` and override what you need:

```python
class BestScore(CampaignController):
    def __init__(self) -> None:
        super().__init__(launch=["sim"])
        self.best = None

    def on_complete(self, result: WorkflowResult) -> None:
        super().on_complete(result)  # keeps the counters
        if result.returncode == 0 and result.final_score is not None:
            self.best = max(self.best or result.final_score, result.final_score)

    def decide(self, obs: dict) -> PolicyResult:
        result = super().decide(obs)  # keeps the launch rule
        result.terminate = self.best is not None and self.best > 0.95
        return result

    def get_summary(self) -> dict:
        return {"best": self.best}
```

| Method | Called |
|---|---|
| `observe(...)` → `dict` | Each policy cycle, to build the observation |
| `decide(obs)` → `PolicyResult` | Each policy cycle. Override `decide_async(obs)` instead to await a model |
| `on_complete(result)` | For each finished workflow; call `super()` |
| `is_goal_reached()` → `bool` | By the default `decide()` |
| `goals()` → `list[Goal]` | At the start |
| `progress(result)` → `float` | For each finished workflow: how far it moved the campaign toward its goal |
| `get_summary()` → `dict` | At the end; returned in `CampaignOutcome.summary` |
| `state()` / `restore(state)` | Every checkpoint / on restart; must be JSON-serializable, or it is not saved |

### What the controller sees

`observe()` builds one dictionary per cycle. A key whose source is not running —
telemetry, for instance — is present but `None`, so read it with `obs.get()`.

| `obs` key | Content |
|---|---|
| `live_reports` | Latest report of each running workflow, by workflow id |
| `wf_types` | Workflow id → workflow type |
| `running`, `queue_snapshot` | Running and queued counts per type |
| `held_requests` | Requests per type that are not in the queue yet, because they wait for a [dependency](workflows.md#dependencies). Count them too when you decide whether to ask for more |
| `budget` | Limits, spending, burn rate and per-type results ([Budgets](budget.md#what-the-controller-sees)) |
| `wf_spend` | Each running workflow's spending so far |
| `learned_cost`, `allocations` | What AuCaM has learned per type, and what each finished workflow got and achieved |
| `goals_unmet` | Names of the goals not met yet |
| `paused` | Ids of the workflows that were sent `PAUSE` and not yet `RESUME`, also from before a restart |
| `quarantined` | Types [set aside](running.md#when-a-type-is-set-aside), each with the reason. Requests for them are dropped, so stop asking for them |
| `telemetry`, `tasks`, `load` | Node readings, task counts and [load](scheduling.md#keeping-the-backlog-in-hand) |

### What the controller returns

`decide()` answers with a `PolicyResult`, which carries every kind of change a
controller can make to a running campaign:

```python
PolicyResult(
    decisions={wf_id: CampaignDecision.CANCEL},
    reasons={wf_id: "diverged"},
    launch_requests=[LaunchRequest.make("sim", context={"seed": 7})],
    cancel_queued={"sim": 2},
    goals=[Goal("best", metric="best_energy", threshold=-8.0, direction="minimize")],
    remove_goals=["old_goal"],
    add_workflows=[WorkflowConfig(name="refine", workflow=refine, ...)],
    terminate=False,
)
```

Every field is optional:

- `decisions` — what to do with running workflows:
    - `CANCEL`: stop it, because it is not worth continuing;
    - `FINISH`: stop it, because it is good enough. It counts as completed;
    - `PAUSE` and `RESUME`: for types with `supports_pause=True`. If the data backend
      cannot be reached, AuCaM sends it again in the next cycle. Both are ignored for a
      workflow that is being cancelled, and
      [pausing stops work, not spending](running.md#pausing-a-workflow).
- `reasons` — why, for `CANCEL` and `FINISH`. Shown in the log, in
  `WorkflowResult.reason` and in the [summary file](running.md#the-summary-file).
- `launch_requests` — new requests. They join the queue, and the scheduler
  decides when each one starts.
- `add_workflows` — [workflow types to add](#adding-workflow-types).
- `cancel_queued` — how many queued requests of a type to drop, at most.
- `goals` — goals to add; one with the same name is replaced.
- `remove_goals` — names of goals to remove.
- `terminate` — `True` ends the campaign.

### Launching follow-up work

The controller decides what runs after a workflow, and how urgent it is:

```python
def on_complete(self, result: WorkflowResult) -> None:
    super().on_complete(result)
    if result.workflow_type == "sim" and result.returncode == 0:
        self.follow_up.append(
            LaunchRequest.make(
                "analysis", LaunchPriority.LOW, context={"energy": result.final_score}
            )
        )


def decide(self, obs: dict) -> PolicyResult:
    result = super().decide(obs)
    result.launch_requests += self.follow_up
    self.follow_up = []
    return result
```

A `LOW` analysis waits until no other work can use the slot; see
[Priorities](scheduling.md#priorities). To run two steps with one priority and one
budget, launch [one chained workflow](workflows.md#chaining-steps-in-one-workflow).

### Adding workflow types

The spec does not have to list every workflow type. The controller can add one at
any time, for example when the first results show what to run next:

```python
def decide(self, obs: dict) -> PolicyResult:
    result = super().decide(obs)
    if self.best is not None and self.best > 0.8 and not self.refining:
        self.refining = True
        result.add_workflows = [
            WorkflowConfig(name="refine", workflow=refine, launch_on_start=False, ...)
        ]
        result.launch_requests.append(LaunchRequest.make("refine", context={"seed": 7}))
    return result
```

- An added type is treated like one from the spec: same budget, same limits, and
  one first request unless `launch_on_start=False`.
- A type cannot be changed or removed once it is there. Use a new name for a
  changed one.
- If the engine lacks one of its `backends`, the type is not added; the log and
  `CampaignOutcome.failure_examples` say why, and the campaign goes on. The controller
  can add a corrected one under the same name.
- [Dependencies](workflows.md#dependencies) cannot be added.
  [Launch follow-up work](#launching-follow-up-work) from the controller instead.
- After a [restart](running.md#checkpoint-and-restart), the controller must add
  its types again. Keep what you need for that in `state()`.

### When the controller fails

If `decide()` raises an error, the campaign keeps going: the built-in rules decide
in that cycle. `CampaignOutcome.controller_errors` counts how often this
happened. If `decide()` might take long, for example because it waits for a
language model, set `decide_timeout_s`; the built-in rules then also step in when
the time is up.

## Goals

A `Goal` is met when a metric crosses a threshold. A campaign can have several,
and it ends when all of them are met. `goal_type` and `goal_n` count as one more
goal: a controller that sets them and also returns goals from `goals()` keeps
launching until the count is reached and every `Goal` is met.

To end a campaign with goals still unmet, return `terminate=True`, without adding
goals in the same result.

```python
Goal(
    "good_structures",
    metric="plddt",
    threshold=85,
    direction="maximize",
    workflows=("fold",),  # types that count; None: all
    count=10,  # how many successful workflows must each meet it
)
```

The metric must be a number, because AuCaM compares it with `threshold`; text
such as `"high"` or `"0.95"` is ignored. AuCaM looks for it in two places, in
this order:

1. **Your controller:** the value under that name in what `observe()` returns.
2. **The workflows:** the best value that any successful workflow reported. After
   `reporter.emit(score=0.8, metrics={"plddt": 91})`, a goal can use
   `metric="plddt"` or `metric="score"`.

With `count` above 1, only the workflows' reports are used. To always use just
one place, set `source="observation"` (your controller) or `source="recorded"`
(the workflows).

If no number is ever found, for example because the name is misspelled, the goal
cannot be met. AuCaM logs a warning and lists the metric in
`CampaignOutcome.goals_without_data`.

## Deciding with ADR

`ADRController` lets a
[radical.adr](https://radical-cybertools.github.io/radical.adr/) policy make
these decisions. See [AI policies](scheduling.md#ai-policies).
