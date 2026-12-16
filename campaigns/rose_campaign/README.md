# ROSE campaign

Getting a good-enough surrogate for less compute.

[ROSE](https://github.com/radical-cybertools/ROSE) runs a **learner**: it
builds a surrogate by active learning, deciding what to simulate next, and it
watches its own progress — a criterion task scores the surrogate every
iteration and ends that learner once the score is good enough.

AuCaM runs the **campaign** those learners belong to: which learners to
start, which to keep running, and when the campaign as a whole has what it
came for.

It showcases one of AuCaM's advances — **a goal that belongs to the campaign
rather than to any single learner** — measured against ROSE already doing
everything it can for itself.

## The capability: a goal the campaign owns

That criterion (`rose/learner.py::_check_stop_criterion`) is exact and cheap,
and AuCaM does not replace it. Its limit is that **the metric belongs to the
learner that produced it**: nothing in one learner's MSE says that another has
already succeeded, so each keeps running until its own surrogate crosses.

AuCaM's goal reads the best MSE across all learners, including those mid-run.
When any one of them reports a surrogate under the threshold, the goal is met
and the campaign ends, cancelling every learner still running — including the
one that reported, whose result is already recorded.

That is why the baseline sets `criterion_threshold` equal to `mse_threshold`
in `campaign_configs/campaign.yaml`: ROSE's criterion fires at exactly the
quality the campaign is asking for, so nothing is held back from it.

## The experiment

Two campaigns, the same learners and the same problem, repeated:

| arm | what it is | |
|---|---|---|
| **rose** | ROSE alone: one learner of each kind, each ending itself on its own criterion | `--mode none` |
| **goal** | + AuCaM watches every learner running and ends the campaign once any one of them reports a good surrogate | *(default)* |

Measured on cpu-hours spent and on the best surrogate returned: a saving
counts only if the goal was met.

## The results

![What AuCaM adds to a ROSE campaign](figures/experiments.png)

Five repeats of each campaign, means with one standard deviation:

| | ROSE alone | + AuCaM goal |
|---|---|---|
| cpu-hours | 0.126 ± 0.010 | **0.050 ± 0.010** |
| best MSE (×10⁻⁵) | 34.5 ± 6.5 | 43.1 ± 4.2 |
| learner-iterations | 23.0 | **8.2** |
| how it ended | `campaign_idle` ×5 | `goals_satisfied` ×5 |

**AuCaM's campaign goal costs 60% less — 2.5x — for a surrogate that still
meets the bar.** The campaigns are 0.076 cpu-hours apart against a spread of
0.010, so five repeats establish it.

The iteration row is the mechanism. Nothing runs faster: the other two
learners stop as soon as the first reports a good surrogate, instead of each
running to its own criterion.

The MSE bars overlap, so there is no quality cost to read here. What they show
is where each campaign stops: ROSE alone polishes past the bar it was asked
for, AuCaM stops at it. The right panel is a pass mark, not a ranking.

## The setup

**The strategies.** A ROSE user does not know which acquisition suits their
response surface, so they run several at once — blind sampling included,
since it is the control every active-learning study carries. Over
40 seeds at these settings, against the 0.0005 threshold in 12 iterations:

| strategy | reaches the threshold | first at iteration | final MSE |
|---|---|---|---|
| `uncertainty` | 40/40 | 6.6 | 0.00011 |
| `coverage` | 38/40 | 9.8 | 0.00033 |
| `random` | **19/40** | 9.2 | 0.00066 |

The `random` row is why these campaigns differ at all: under ROSE alone a
learner that never reaches the threshold runs all 12 iterations and is paid
for. The mapping is in `rose.strategies`: `random` on the cheap 1-cpu
`sequential_al`, `uncertainty` on `parallel_al`, and `algo_select` racing
`coverage` against `uncertainty`.

**The numbers that decide whether this measures anything.** Each was set from
measurement, and each has a value that silently produces a campaign with
nothing to show:

| | | why |
|---|---|---|
| `n_labeled` | 30 | the response is 1-D, so at 100 every learner is already under the threshold at iteration 1 |
| `mse_threshold` | 0.0005 | reached partway through a run; 0.0025 is crossed at iteration 2 and the campaign ends before it has done anything |
| `criterion_threshold` | 0.0005 | **equal to the goal** — see above |
| `max_iter` | 12 | how long a learner that never converges keeps running |
| `capacity` | 4 cpus | fits three learners at once, so there are always others still running when one succeeds |

**Score polarity.** ROSE's criterion is MSE, where lower is better; AuCaM's
policies read a score as higher-is-better. The workflows emit
`score = -log10(mse)` for the policy and the raw value as `metrics["mse"]` for
`Goal(direction="minimize")`. *Read goals off the metric, never off the score.*

**Not all three types can be watched.** `sequential_al` and `parallel_al`
`start()` as async iterators yielding an `IterationState` per iteration, so
they report as they go and can be stopped between iterations.
`AlgorithmSelector.start()` is a plain coroutine returning a dict — nothing is
observable until it finishes, so AuCaM can bound what it spends but cannot
see its progress or stop it early.

## Running it

ROSE and scikit-learn alongside AuCaM:

```bash
pip install -e /path/to/ROSE
pip install scikit-learn matplotlib

REPEATS=5 ./run_experiments.sh    # the sweep, then the figure
python plot_results.py            # redraw without re-running
```

One arm on its own: `python run_campaign.py --mode none` (and the flags in the
experiment table above).

`--engine concurrent` (the default) runs tasks in this process's working
directory, which is what the task scripts' `--workdir` chaining assumes;
`--engine dragon` is the Delta configuration. On Delta, set `--account` in
`delta_sbatch.sh` and `sbatch` it; `delta_env_setup.sh` exports the paths
`campaign_hpc.yaml` expands and reports any missing dependency.

## Reading the summary

`converged` can exceed `succeeded`, and that is correct: `succeeded` is who
*finished*, `converged` is who got the science done. A `goal` run, as logged:

```
exit_reason=goals_satisfied
succeeded=0   cancelled={'sequential_al': 2, 'parallel_al': 1}
converged=1
```

Nothing succeeded; the science was done. A `rose` run ends the other way
round — `campaign_idle`, every learner finished, `succeeded=3` — because there
is no campaign goal to cut them short.

## Files

| | |
|---|---|
| `run_campaign.py` | CLI, spec assembly, the modes |
| `workflows.py` | one workflow per ROSE learner class; reporting and stopping |
| `controller.py` | modes, the campaign goal, the bandit's reward, the summary |
| `config.py`, `campaign_configs/` | YAML-backed configuration and the task command lines |
| `tasks/` | the four scripts ROSE runs — a stand-in for a real simulation campaign |
| `run_experiments.sh`, `plot_results.py` | the sweep and the figure |
| `delta_env_setup.sh`, `delta_sbatch.sh` | Delta environment and job script |

Two things in `tasks/` are load-bearing and fail silently if changed:
`sim.py` draws the starting sample **once per learner** (ROSE calls the
simulation every iteration, and redrawing would discard what active learning
had selected), and `check_mse.py` prints **a bare float and nothing else**,
because ROSE reads the criterion task's stdout as the metric.

`runs/`, `results/` and `logs/` are generated and git-ignored; `figures/` is
committed.
