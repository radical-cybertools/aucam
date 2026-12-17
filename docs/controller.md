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
| `state()` / `restore(state)` | Every checkpoint / on restart; must be JSON-serializable |

### What the controller sees

| `obs` key | Content |
|---|---|
| `live_reports` | Latest report of each running workflow, by workflow id |
| `wf_types` | Workflow id → workflow type |
| `running`, `queue_snapshot` | Running and queued counts per type |
| `budget` | Limits, spending, burn rate, capacity and per-type results ([Budgets](budget.md#what-the-controller-sees)) |
| `wf_spend` | Each running workflow's spending so far |
| `learned_cost`, `allocations` | What AuCaM has learned per type, and what each finished workflow got and achieved |
| `telemetry`, `tasks`, `load` | Node readings, task counts and [load](scheduling.md#load-aware-launching) |

### What the controller returns

```python
PolicyResult(
    decisions={wf_id: CampaignDecision.CANCEL},  # or FINISH, PAUSE, RESUME
    reasons={wf_id: "diverged"},  # reaches the log and WorkflowResult.reason
    launch_requests=[LaunchRequest.make("sim", context={"seed": 7})],
    cancel_queued={"sim": 2},  # drop up to 2 queued requests of a type
    goals=[Goal("best", metric="best_energy", threshold=-8.0, direction="minimize")],
    remove_goals=["old_goal"],
    terminate=False,  # True ends the campaign
)
```

- **`FINISH` or `CANCEL`?** Both stop a running workflow in the same way.
  `FINISH` means it is done and good enough, and counts as completed; `CANCEL`
  means it is not worth continuing.
- **Scaling a type down:** cancel running workflows *and* drop queued requests,
  or the freed slots are refilled from the queue.

### When the controller fails

If `decide()` raises, the built-in rules decide that cycle and the campaign keeps
going; `CampaignOutcome.controller_errors` counts such cycles. Set
`decide_timeout_s` to do the same for a `decide()` that is too slow, e.g. one
that waits for a language model.

## Goals

A `Goal` is met when a metric crosses a threshold. The campaign ends when all of
its goals are met.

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

By default the value comes from the observation, or else from the best that
successful workflows reported (`source="auto"`). If a goal's metric never gets a
usable value, AuCaM says so in `CampaignOutcome.goals_without_data`.

## Deciding with ADR

`ADRController(policy)` makes these decisions with a
[radical.adr](https://radical-cybertools.github.io/radical.adr/) `Policy`. Its
spawn, cancel, goal and stop actions become AuCaM's. If the policy fails or
times out, the built-in rules decide that cycle. See
[AI policies](scheduling.md#ai-policies) for using the same policy to rank
workflow types.
