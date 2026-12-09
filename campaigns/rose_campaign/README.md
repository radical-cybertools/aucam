# ROSE campaign

Several surrogates, one allocation: what AuCaM adds to ROSE.

[ROSE](https://github.com/radical-cybertools/ROSE) runs **learners**: it
builds a surrogate by active learning, deciding what to simulate next, and
stops a learner once a criterion task scores its surrogate under a bar. It
can also run several strategies on one problem: `AlgorithmSelector` races
them and picks one, and `ParallelActiveLearner` runs them side by side.

AuCaM runs the **campaign** those learners belong to. Here the campaign has
to deliver a validated surrogate for each of three targets, on one shared
allocation, and nobody knows in advance which strategy each target needs.

## Why this campaign

An earlier version of this campaign had one target and one claim: stop every
learner once any of them reaches the bar. ROSE already does that. A ROSE
user writes `break` in `async for state in learner.start(...)` when
`state.should_stop`, and ROSE stops the rest. So that version showed nothing
ROSE cannot do for itself.

This version asks for what is outside one learner group's scope: several
targets sharing one allocation, a validation step the result has to pass,
and decisions taken across learners and targets while they run. ROSE's
baselines are given everything ROSE has, including that `break`.

## The targets

The response is `tanh(sharpness · (x − 0.5))` plus noise; each target has
its own bar. Measured by `calibrate_targets.py`, 40 seeds per strategy, with
ROSE's criterion at the bar and 12 iterations:

| target | sharpness | bar (MSE) | `random` | `coverage` | `uncertainty` |
|---|---|---|---|---|---|
| smooth | 4 | 5e-4 | 40/40 | 40/40 | 37/40 |
| front | 12 | 5e-4 | 21/40 | 39/40 | 40/40 |
| steep | 40 | 2.5e-4 | 1/40 | 0/40 | 31/40 |

Three facts make this a campaign problem rather than a learner problem:

- **No strategy is best everywhere.** `random` and `coverage` are fastest on
  the smooth target and nearly useless on the steep one.
- **Some learners never get there.** ROSE's criterion fires only on success,
  so on its own a learner that will not reach the bar runs to `max_iter`.
- **ROSE's criterion lets bad surrogates through.** It scores every
  iteration on one fixed set of 500 points and stops at the first pass. Of
  249 surrogates it passed, 34 — one in seven — are over the bar on fresh
  data. Every arm here counts a target as delivered only if its surrogate
  passes validation on 20 000 fresh points (`tasks/validate.py`).

## What AuCaM does

`controller.py::MultiTargetController`, with the AuCaM feature each step uses:

| | what | AuCaM feature |
|---|---|---|
| 1 | Starts one learner per target and strategy, a target's learners together; the capacity (6 cpus) holds two targets' worth, so the third waits | `LaunchRequest` with `context` (strategy), FIFO queue |
| 2 | Cancels a learner whose best MSE is twice what another learner on its target had at the same iteration, from iteration 3 | `PolicyResult.decisions` with `reasons` |
| 3 | Cancels a learner that keeps spending without improving | `CostCancelRule` per target |
| 4 | A learner that meets ROSE's criterion releases a validation of its surrogate | `WorkflowDependency` with a condition; the validator gets the learner as `context["source"]` |
| 5 | While a target is being validated, its other learners are paused; resumed if validation fails, cancelled if it passes | `CampaignDecision.PAUSE` / `RESUME` / `CANCEL`, `supports_pause` |
| 6 | After a failed validation, or when a target has nothing left running, continues the target **from the most advanced learner's data**, so simulations already paid for are kept; with the strategy doing best on the target, or a different one if that one stalled on this data | `LaunchRequest.context` (warm start); `sim.py --warm_start` |
| 7 | Ends when every target has a validated surrogate; a delivered target's queued learners are dropped and its cpus go to the open targets | one `Goal` per target (`workflows=`, `source="recorded"`), `cancel_queued`, shared `capacity` |
| 8 | Charges every workflow and reports per target and per campaign | spending accounting |

The settings in step 2 come from `calibrate_targets.py`: over 120
target-runs, cancelling from iteration 3 at 2× uses 23% fewer
learner-iterations than stopping at the first success alone, and cancels a
learner that would have converged on 2 of them — targets that step 6 then
continues.

## The experiment

Three arms, the same targets, capacity (6 cpus), learners and `max_iter` (12):

| arm | what it is | |
|---|---|---|
| **selector** | ROSE `AlgorithmSelector` per target: every strategy to its criterion or `max_iter`, then ROSE picks one | `--mode selector` |
| **parallel** | ROSE `ParallelActiveLearner` per target, one learner per strategy, stopped at the first success | `--mode parallel` |
| **campaign** | AuCaM steering single ROSE learners across all three targets | *(default)* |

In both baselines ROSE makes every decision; AuCaM only runs the workflows
and accounts for them. Repeat *i* uses seed *i* in every arm, which sets the
order in which targets start.

## The results

![Three surrogates, one allocation](figures/experiments.png)

**Preliminary: 7 repeats of each arm**, means ± one standard deviation
(`python summarize_results.py`). A full sweep is `REPEATS=10 ./run_experiments.sh`.

| | selector | parallel | campaign |
|---|---|---|---|
| targets delivered, validated | 2.43 ± 0.53 (17/21) | 2.71 ± 0.49 (19/21) | **3.00 ± 0 (21/21)** |
| cpu-hours | 0.201 ± 0.016 | 0.137 ± 0.032 | **0.117 ± 0.023** |
| simulations | 1050 ± 56 | 797 ± 77 | 833 ± 124 |
| minutes to finish | 2.40 ± 0.22 | 1.62 ± 0.28 | **1.48 ± 0.37** |

**What the campaign did**, over the 7 repeats: cancelled 31 learners for
falling behind and 1 for stalling; ran 33 validations, of which 10 failed;
continued a target from another learner's data 11 times (9 after a failed
validation). Every failed validation was recovered.

**How to read it.**

- **Delivery is the clearest difference.** Every target the baselines missed
  was a surrogate their learner group returned as converged, or as the best
  it had, that failed validation; neither baseline has a step that could act
  on that. The campaign caught 10 such surrogates and continued from them.
- **Cost:** the campaign spent 15% less than ROSE's parallel learners with
  the early stop and 42% less than `AlgorithmSelector`, while doing that
  extra work. The difference from the parallel arm (0.020 cpu-h) is smaller
  than its spread (0.023–0.032), so 7 repeats do not establish it; against
  the selector it is clear.
- **Simulations** are about the same as the parallel arm (833 vs 797, well
  within the spread), and a fifth fewer than the selector's.

## What this does not show

- The problem is small and synthetic: a 1-D response and k-NN surrogates, so
  that a sweep runs in an hour on a laptop. The numbers say how the arms
  compare here, not how much any real campaign would save.
- The decisions are rules written for this campaign (`controller.py`), not
  something AuCaM learns. AuCaM supplies the mechanisms — cancelling,
  pausing, dependencies, launching with context, goals per target, shared
  capacity and accounting — and the controller decides with them.
- A determined ROSE user could write all of this by hand around ROSE's
  learners. What AuCaM gives is that it does not have to be written for each
  campaign: the same controller interface runs on a laptop and under Dragon
  on Delta, with checkpoints, spending limits and a summary.

## The setup

| | | why |
|---|---|---|
| `n_labeled` | 30 | the response is 1-D, so at 100 every learner is under its bar at iteration 1 |
| `noise` | 0.005 | the MSE floor (≈ noise², 2.5e-5) is ten times under the tightest bar |
| `max_iter` | 12 | per learner, in every arm |
| `capacity` | 6 cpus | two baseline groups (3 cpus each) at once, so the third target waits, in every arm |
| `probe_iterations`, `dominance_factor` | 3, 2.0 | see `calibrate_targets.py` |
| `stall_cpu_hours` | 0.008 | about 2.5 iterations without a 5% improvement |

**Score polarity.** ROSE's criterion is MSE, where lower is better; AuCaM
reads a score as higher-is-better. The workflows emit `score = -log10(mse)`
and the raw values under `metrics`. *Read goals off the metric, never off the
score.*

## Running it

ROSE and scikit-learn alongside AuCaM:

```bash
pip install -e /path/to/ROSE
pip install scikit-learn matplotlib

REPEATS=10 ./run_experiments.sh   # the three arms, then the figure
python summarize_results.py       # the numbers above
python plot_results.py            # redraw without re-running
python calibrate_targets.py       # the target and cancel-rule measurements
```

One arm on its own: `python run_campaign.py --mode selector` (or `parallel`;
no `--mode` for the campaign).

`--engine concurrent` (the default) runs tasks in this process's working
directory; `--engine dragon` is the Delta configuration. On Delta, set
`--account` in `delta_sbatch.sh` and `sbatch` it; `delta_env_setup.sh`
exports the paths `campaign_hpc.yaml` expands and reports any missing
dependency.

## Files

| | |
|---|---|
| `run_campaign.py` | CLI and the spec for each arm |
| `controller.py` | the campaign's controller, and the baselines' bookkeeping |
| `workflows.py` | the ROSE learner, the validator and the two baselines |
| `config.py`, `campaign_configs/` | YAML-backed configuration and the task command lines |
| `tasks/` | the scripts ROSE runs, and `validate.py` — a stand-in for a real simulation campaign |
| `run_experiments.sh`, `plot_results.py`, `summarize_results.py` | the sweep, the figure, the numbers |
| `calibrate_targets.py` | the targets and the cancel rule, measured offline |
| `delta_env_setup.sh`, `delta_sbatch.sh` | Delta environment and job script |

Two things in `tasks/` are load-bearing and fail silently if changed:
`sim.py` draws the starting sample **once per learner** (ROSE calls the
simulation every iteration, and redrawing would discard what active learning
had selected), and `check_mse.py` and `validate.py` print **a bare float and
nothing else**, because the caller reads stdout as the metric.

`runs/`, `results/` and `logs/` are generated and git-ignored; `figures/` is
committed.
