# Demo campaign

One self-contained file, `run_campaign.py`, that uses every AuCaM feature a
campaign normally needs. It runs in a few seconds: no YAML, no cluster.

```bash
cd campaigns/demo_campaign
python run_campaign.py
```

## What it runs

| Workflow | Behaviour |
|---|---|
| `fast_sim` | 6 steps, converges ~70 % of the time. Kept queued by a `LaunchRule`. |
| `precise_sim` | 10 steps, converges ~90 % of the time. Queued by `decide()`, at HIGH priority once a good score has been seen. |
| `analysis` | Runs after every successful sim (`WorkflowDependency`). |

The engine has two backends. The sims run on the first, `compute`; `analysis` names
`local`.

Sims that score below 0.3 are cancelled. The campaign ends after 4 analyses, or
when a sim reaches a score of 0.99. It also has a `Goal`, that some sim scores at
least 0.7, and waits for that too.

## Watch AuCaM react

| Option | What changes |
|---|---|
| `--overspend` | `precise_sim` ignores its spending limit; AuCaM cancels it |
| `--overcpu` | `precise_sim` uses twice its CPUs; AuCaM tolerates that and charges it as usual |
| `--missing-backend` | The engine has no `local` backend; AuCaM refuses the campaign before anything starts |
| `--refine` | A sim with a good score makes the controller add a new workflow type, which continues from that score |
| `--bad-reports` | `fast_sim` reports malformed fields; AuCaM drops them with a `[REPORT]` warning |
| `--bad-score` | `fast_sim` reports the goal metric as text; AuCaM reports a goal without data |
| `--policy science` | The bandit's reward is the final score, not completion |
| `--policy bandit_tight` | Less exploration |
| `--policy custom` | A policy that prefers the type that last succeeded |
| `--policy fifo` | Queue order, no learning |
| `--policy learn` | Also learns how much each sim should get |
| `--policy adr` | A rule on top of the bandit: while most recent sims are cancelled, one sim runs at a time |
| `--policy llm` | A language model at `$AUCAM_LLM_ENDPOINT` ranks the types; without one, the bandit decides |
| `--goal-analyses`, `--max-concurrent` | The goal, and how many workflows run at once |
| `--summary PATH` | Where to write the summary (default: here; `""` writes nothing) |
| `-v` | Every launch and policy cycle |

For example, `--overspend` logs:

```
[WORKFLOW-demo.precise_sim.…] spending limit exceeded cpu_hours=0.0039 > 0.00375 — auto-cancel
[WORKFLOW-demo.precise_sim.…] CANCEL signal sent; grace 2s
[precise] CANCEL received at step 14 — stopping
[WORKFLOW-demo.precise_sim.…] CANCELLED wall=0.7s rc=-1 cancel=graceful
```

`--missing-backend` prints:

```
The campaign did not start: workflow 'analysis': Unknown backend 'local': the engine's backends are 'compute'
```

### Adding a workflow type while the campaign runs

`--refine` logs:

```
[controller] precise_sim reached 0.89: adding workflow type refine_1
[CM] demo: workflow type 'refine_1' added
```

`refine_1` is not in the spec: its starting score is known only once a sim has
finished. Each better sim adds another type, and AuCaM gives each one its own limits,
and learns its cost and success separately. The campaign ends when a run reaches 0.99.

## A simulation and its analysis: one workflow or two?

```bash
python chained_workflows.py
```

A second, smaller campaign. Its controller launches one urgent case as a chain,
`sim_then_analysis`, with one `HIGH` request and one spending limit. The other
analyses are separate workflows with `LOW` priority, so they wait for the sims:

```
sim_then_analysis  finished: score 0.596, spent 0.0025 of 0.0040 cpu_hours
sim                finished: score 0.844, spent 0.0020 of 0.0030 cpu_hours
...
analysis           finished: score 0.156, spent 0.0005 of 0.0010 cpu_hours
...
```

[When to use which](https://radical-cybertools.github.io/aucam/workflows/#chaining-steps-in-one-workflow)

## Reading the code

- `make_sim()` — a workflow that reads its limit, reports its spending and stops
  on CANCEL.
- `create_engine()` and `analysis()` — two named backends, and a workflow that
  names one of them.
- `ShowcaseController` — every controller hook in use.
- `refine_config()` — makes a workflow type during the run; `on_complete()` decides
  when, and `decide()` adds it.
- `scheduler.py` — the policies behind `--policy`.

For the same campaign on a cluster, see
[`../hpc_campaign/`](../hpc_campaign/README.md). Concepts and API are in the
[documentation](https://radical-cybertools.github.io/aucam/).
