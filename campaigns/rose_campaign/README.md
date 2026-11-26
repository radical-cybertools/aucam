# ROSE campaign

AuCaM managing [ROSE](https://github.com/radical-cybertools/ROSE) learners as
campaign workflows: ROSE builds surrogates by active learning, AuCaM decides
which learners get resources, how long they keep them, and when the campaign
has what it came for.

## How the two fit together

AuCaM passes its own AsyncFlow engine to any workflow block that declares a
`flow` parameter (`_wants_flow` in `src/aucam/campaign.py`), and that engine is
exactly what ROSE's learners take as their constructor argument. So ROSE's
simulation, training and active-learning tasks register on the engine already
running the campaign — one engine, no nesting. `ddsim_aucam` uses the same
mechanism for `MiniAppsWorkflow`.

Three ROSE flavours, one workflow type each:

| Type | ROSE class | What one workflow is |
|---|---|---|
| `sequential_al` | `SequentialActiveLearner` | one learner, one iteration at a time |
| `parallel_al` | `ParallelActiveLearner` | `parallel_learners` learners inside one workflow |
| `algo_select` | `AlgorithmSelector` | the strategies in `rose.algorithms`, raced by ROSE |

### They are not equally steerable

`SequentialActiveLearner.start()` and `ParallelActiveLearner.start()` are async
iterators yielding an `IterationState` per iteration, so the adapter reports the
criterion metric as it goes and checks for a CANCEL signal between iterations:
AuCaM can see a learner going nowhere and stop it.

`AlgorithmSelector.start()` is a plain coroutine returning a dict. Nothing is
observable until it finishes, so AuCaM can bound what it spends but cannot
steer or cancel it. That asymmetry is the subject of experiment 3, not a
limitation to work around.

### Score polarity

ROSE's criterion here is MSE, where lower is better, but AuCaM's scheduling
policy and cancel rules read a workflow's score as higher-is-better. The
adapters therefore emit two things:

* `score = 1/(1+mse)` — bounded, rising as the surrogate improves, for the
  policy and the cancel rules;
* `metrics["mse"]` — the raw criterion value, for `Goal(direction="minimize")`.

**Read goals off the metric, never off the score.** Note this differs from
`ddsim_aucam`, which emits MSE as the score directly; if the policy really is
higher-is-better, that arrangement rewards the worse arm, and it is worth
checking before copying.

## The three experiments

```bash
python run_campaign.py --experiment 1    # steering across the three flavours
python run_campaign.py --experiment 2    # a quality bar: N converged surrogates
python run_campaign.py --experiment 3    # AuCaM steering vs ROSE's own selector
```

1. **Steering.** All three flavours launch; AuCaM's policy decides who gets
   resources. Ends when any surrogate reaches `rose.mse_threshold`, or after
   `controller.goal_n` learners finish.
2. **Quality bar.** `Goal(metric="mse", direction="minimize", count=converged_n)`
   — *several* learners must each have driven their surrogate below the
   threshold, not just one. One finisher no longer ends the campaign.
3. **Steered against unsteered.** `Goal(..., workflows=("sequential_al",
   "parallel_al"))` scopes the goal to the flavours AuCaM can actually steer,
   so ROSE's `AlgorithmSelector` running alongside cannot satisfy it on their
   behalf. The comparison is then between what steering achieves and what the
   selector achieves for the same budget.

Experiments 2 and 3 are the first real users of `count` and `workflows`, added
in #30.

## Running it

ROSE must be importable:

```bash
source ~/projects/ve/campaign/bin/activate
pip install -e ~/projects/ROSE
pip install scikit-learn              # the task scripts need it
python run_campaign.py --experiment 1
```

The task scripts run under the same interpreter as the campaign
(`rose.python` is empty by default, so `sys.executable`), so scikit-learn has
to be in *that* environment — a system-wide copy will not be found.

On Delta, set `--account` in `delta_sbatch.sh`, then:

```bash
sbatch delta_sbatch.sh --experiment 2
```

`delta_env_setup.sh` exports `ROSE_PYTHON` and `ROSE_RUN_DIR`, which
`campaign_hpc.yaml` expands, and reports any missing dependency.

## Reading the summary

`get_summary()` reports `succeeded` (learners that finished with rc 0),
`completed` / `cancelled` / `failed` (the base controller's per-type counts)
and `converged` (learners whose surrogate reached `rose.mse_threshold`).

**`converged` can exceed `succeeded`, and that is correct.** A learner that
drove its surrogate under the threshold and was then cancelled — because
another learner had satisfied the campaign goal and AuCaM stopped the rest —
did converge. The two counts answer different questions: `succeeded` is who
finished, `converged` is who got the science done.

Experiment 1, as actually run:

```
exit_reason=goals_satisfied
succeeded=1  completed={'algo_select': 1}
cancelled={'sequential_al': 1, 'parallel_al': 1}
converged=2
best_mse_by_type={'algo_select': 0.00208, 'parallel_al': 0.00244,
                  'sequential_al': 0.00300}
```

`algo_select` reached the bar and finished; `parallel_al` had reached it too
and was cancelled when the goal was met; `sequential_al` was cancelled short
of it. One succeeded, two converged.

Experiment 2 on the same stand-in, showing `Goal(count=2)` ending the campaign
as soon as the second learner is under the bar:

```
exit_reason=goals_satisfied
succeeded=2  completed={'algo_select': 1, 'parallel_al': 1}
cancelled={'sequential_al': 1}
converged=2
best_mse_by_type={'algo_select': 0.00230, 'parallel_al': 0.00173,
                  'sequential_al': 0.00270}
```

`sequential_al` was still above the threshold and was cancelled once the other
two had satisfied the count.

## The task scripts

`tasks/` holds the four scripts ROSE runs — `sim.py`, `train.py`, `active.py`,
`check_mse.py` — a self-contained stand-in for a real simulation campaign.
Three things about them are load-bearing:

* **`check_mse.py` prints a bare float and nothing else.** ROSE reads the
  criterion task's stdout as the metric (`float(stop_task_result)` in
  `rose/learner.py`). A label or a second line breaks the learner.
* **Every script takes `--workdir`.** They chain through pickle files
  (`sim_output.pkl` → `train_output.pkl` → `acl_output.pkl`), so each workflow
  — and each learner inside a parallel workflow — gets its own directory.
  ROSE's own examples use the current directory, which is fine for one learner
  and silently corrupts a campaign running several.
* **The response is a steep front**, `tanh(12·(mean(x) − 0.5))`, not something
  smooth. Against a smooth response and a uniform pool, blind random sampling
  is already near-optimal coverage and no strategy can beat it — the campaign
  would be measuring nothing.

### An honest caveat about the stand-in

On this synthetic problem the strategies differ clearly, which is what the
selector and the bandit need, but `random` remains competitive with
`coverage` and beats `uncertainty`:

```
uncertainty  0.0046 0.0131 0.0155 0.0157 0.0158 0.0196
coverage     0.0607 0.0630 0.0151 0.0131 0.0109 0.0095
random       0.0148 0.0040 0.0021 0.0013 0.0009 0.0007
```

Uncertainty-by-neighbour-spread spends its budget where the *noise* is rather
than where the model is wrong, and concentrating labels in one band leaves a
k-NN surrogate worse elsewhere. That is a real failure mode and a fair reason
to race strategies rather than assume one — but do not read these numbers as a
claim about active learning. Swap `tasks/` for the real simulation before
drawing conclusions about strategies.

## Execution backends

`--engine concurrent` (the default) runs tasks in this process's working
directory, which is what the `--workdir` chaining above assumes.

`--engine dragon` is the Delta configuration. **`--engine radical` needs
thought first**: RADICAL-Pilot gives every task its own sandbox directory, so
the pickle chain between tasks will not resolve without staging the files
explicitly. Either stage them in the task descriptions or point `--workdir` at
a shared path both tasks can reach.

## Files

| | |
|---|---|
| `run_campaign.py` | CLI, spec assembly, the three experiments |
| `workflows.py` | the three ROSE adapters, score emission, cancellation |
| `controller.py` | goals per experiment, best-MSE tracking, summary |
| `config.py` | YAML-backed configuration and the task command lines |
| `campaign_configs/` | `global.yaml`, `campaign.yaml` (local), `campaign_hpc.yaml` (Delta) |
| `tasks/` | the four ROSE task scripts |
| `delta_env_setup.sh`, `delta_sbatch.sh` | Delta environment and job script |
