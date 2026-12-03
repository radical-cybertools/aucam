# ROSE campaign

AuCaM managing [ROSE](https://github.com/radical-cybertools/ROSE) learners as
campaign workflows: ROSE builds surrogates by active learning, AuCaM decides
which learners get resources, how long they keep them, and when the campaign
has reached its goal.

## How the two fit together

A ROSE learner is built on the AsyncFlow engine already executing the
campaign, which AuCaM hands to each workflow, so ROSE's simulation, training
and active-learning tasks are the campaign's own tasks. No nesting, no second
engine.

ROSE's learners come in three families: active learning (`rose.al`),
reinforcement learning (`rose.rl`) and uncertainty quantification (`rose.uq`).
This campaign uses active learning. `workflows.py` turns each of its classes
into a workflow type: build the ROSE learner, run it, and report progress to
the campaign as it goes.

| Type | ROSE class | What one workflow is |
|---|---|---|
| `sequential_al` | `SequentialActiveLearner` | one learner, one iteration at a time |
| `parallel_al` | `ParallelActiveLearner` | `parallel_learners` learners inside one workflow |
| `algo_select` | `AlgorithmSelector` | ROSE races the strategies in the config's `algorithms` list |

**They are not equally steerable.** The first two `start()` as async iterators
yielding an `IterationState` per iteration, so the workflow reports the
criterion metric as it goes and checks for a CANCEL signal between iterations.
`AlgorithmSelector.start()` is a plain coroutine returning a dict: nothing is
observable until it finishes, so AuCaM can bound what it spends but cannot
steer or cancel it.

**Score polarity.** ROSE's criterion here is MSE, where lower is better, but
AuCaM's scheduling policy and cancel rules read a score as higher-is-better.
The workflows therefore emit `score = -log10(mse)` for the policy and the raw
value as `metrics["mse"]` for `Goal(direction="minimize")`. *Read goals off
the metric, never off the score.*

## The experiment

One question: **what is a campaign goal worth?** AuCaM is told what the
campaign is for — a surrogate with MSE under `rose.mse_threshold` — and stops
as soon as a learner reports one.

It is compared against the two ways you would run these same ROSE learners
without a campaign manager: submit a batch and take the best of it, or keep
the machine busy until the allocation runs out. All three have the same
learner types available on the same problem; what differs is how many of each
get to run, and how the campaign ends.

| campaign | what it is | how to run it |
|---|---|---|
| **goal** | AuCaM stops the campaign when the science is in | `python run_campaign.py` |
| **single batch** | submit one learner of each kind, take the best | `--mode none` |
| **no goal** | keep launching until the allocation is gone | `--mode budget` |

`--mode` controls two things that sound like one: the **launch rules** — a
`LaunchRule` per type, which keeps requesting learners so there is always more
work than capacity — and **the goal**, a quality threshold
(`rose.mse_threshold`) checked against the MSE the controller reports.

* `goals` — both: AuCaM ends the campaign once the controller reports an MSE
  under the threshold.
* `none` — neither: the campaign ends when the batch it launched has finished.
* `budget` — launch rules only: with no threshold, the campaign ends when the
  allocation is gone.

Both measures matter and the figure shows both: spending less is only worth
something if the campaign still reached its goal.

## Running it

The campaign's virtual environment needs ROSE and scikit-learn alongside
AuCaM:

```bash
pip install -e /path/to/ROSE
pip install scikit-learn
python run_campaign.py            # one run; ./run_experiments.sh does the sweep
```

The task scripts run under the same interpreter as the campaign. To use a
different one — a second environment holding whatever the real simulation
needs — point `rose.python` at it in `campaign_configs/campaign.yaml`.
Environment variables are expanded, so the path can come from the environment
rather than the file (`python: "${ROSE_PYTHON}"`, as `campaign_hpc.yaml`
does); the same applies to `rose.run_dir` and `checkpoint_dir`.

On Delta, set `--account` in `delta_sbatch.sh`, then `sbatch delta_sbatch.sh`.
`delta_env_setup.sh` exports `ROSE_PYTHON` and `ROSE_RUN_DIR`, which
`campaign_hpc.yaml` expands, and reports any missing dependency.

## The setup

`campaign_configs/campaign.yaml`:

| | |
|---|---|
| Workflow types | 3, one per active-learning learner class |
| Learners requested | unbounded in `goals` and `budget` mode: a `LaunchRule` per type keeps requesting them |
| Running at once | `max_concurrent: 3` workflows, `capacity: {cpus: 4}` — one learner of each type needs 5 cpus, so something is always waiting |
| CPUs per learner | 1 (`sequential_al`), 2 (`parallel_al`), 2 (`algo_select`) |
| Allocation | 0.4 cpu-h with a goal; 0.8 without one |
| Per-learner limit | 0.07 cpu-h (`sequential_al`), 0.13 (the other two) — a starting estimate, not a fixed cap |
| The threshold | MSE ≤ 0.0005, crossed around iteration 4 of 12 |
| ROSE's own criterion | MSE ≤ 0.00005, below what any strategy reaches, so a learner works until AuCaM stops it |
| ROSE iterations | `max_iter: 12` per learner |
| Scheduling policy | `bandit`; backend `concurrent` |

The surrogate problem (`tasks/`) is a steep `tanh` front: 30 initial labelled
points, a pool of 500 candidates, 10 labelled per iteration, 500 held-out
points scored by the criterion, response noise 0.005, so the achievable MSE
floor is about 2.5e-5.

Three of those numbers decide whether the experiment measures anything at
all. Each was set from measurement, and each had a value that silently
produced a campaign with nothing to steer.

**`n_labeled: 30`** — the labelled points a learner starts with, before it
picks any of its own.

The stand-in simulation takes a single input (`n_features: 1`), so 100
starting points already map it to the noise floor: every learner's first
report was under the threshold, and there was nothing to steer. From 30, the
first report is around 0.008 — sixteen times the threshold — and falls to the
floor over a dozen iterations.

**`capacity: {cpus: 4}`.** Raising it does not help: the goal needs one
learner to cross the threshold, so every extra learner running alongside adds
cpu-hours without bringing that moment closer.

**`mse_threshold: 0.0005`.** The controller reports the best MSE across
everything running at once — three workflows, and `parallel_al` itself reports
the best of its two internal learners — so about four draws, whose minimum
sits well below any single learner's curve. Pick the threshold from one curve
and it comes out too loose: 0.0025 looked like a mid-run value, but across
four draws it is crossed at iteration 2 and the campaign stops on its first
report. 0.0005 is reached partway through every run, and is twenty times above
the noise floor.

## The results

`./run_experiments.sh` runs each campaign `REPEATS` times and draws the
figure, archiving any previous sweep first. One JSON per run lands in `results/`, its
log in `logs/`, the figure in `figures/`.

Repeats matter: a campaign draws its data at random, and which learner crosses
the threshold first varies from run to run, so a single run cannot separate a
saving from noise.

![What a campaign goal is worth](figures/experiments.png)

Three repeats, means:

| campaign | cpu-hours | best MSE | learners run | how it ended |
|---|---|---|---|---|
| **goal** | **0.058** | 3.2e-4 | 3 | `goals_satisfied` — the threshold was crossed 3 to 5 iterations into a possible 12 |
| single batch | 0.194 | 6.7e-5 | 3 | `campaign_idle` — the batch finished |
| no goal | 0.758 | 6.9e-5 | 16 | `spending_limit` — allocation gone |

Worth knowing when reading those: the `goal` campaign never launches
`algo_select`. With 4 cpus and `max_concurrent: 3`, the launch rules fill the
campaign with one `parallel_al` and two `sequential_al` — exactly 4 cpus and
3 workflows — and the goal is reached before the 2-cpu selector gets a slot.
The single-batch campaign launches one of each because `launch_on_start` is
all it has. So the three are not running identical mixes, and the saving is
partly that AuCaM never needed the third type.

**70% less compute for a surrogate that reaches the goal.** AuCaM stopped the
campaign mid-run each time, with three learners in flight, and all three were
cancelled where they stood. The saving is the part of those learners that
would have gone into polishing a surrogate past the goal — so the right panel
is a pass mark, not a ranking: all three are under the line, and being further
under is not better.

**It stops at iteration 3 because the goal is checked against *running*
learners.** A `Goal` looks up its metric in what the controller publishes each
cycle, and `RoseController.observe` publishes `mse` from the learners still
running. With only finished workflows to read, the campaign would not notice a
good surrogate until a learner had run all twelve.

**The no-goal campaign is the more interesting baseline.** It spent four times
the single-batch one — sixteen learners against three — and came back with the
same surrogate, 6.9e-5 against 6.7e-5. Each learner is an independent draw at
the same problem, so the best of sixteen barely beats the best of three. A
campaign with no stopping condition does not merely overspend; it overspends
for nothing.

**What is saved is whatever is left of a learner when the threshold is
crossed.** A learner can run twelve iterations. Here the threshold was crossed
around the fourth, so about two-thirds of each learner never ran. A stricter
threshold is crossed later and saves less; a looser one is crossed sooner and
saves more. So it is that fraction, not the 70%, that says what to expect on
a different problem.

## What this campaign could not show

AuCaM also schedules (a UCB bandit over workflow types) and cancels
(`CostCancelRule`, and the peer-relative rule in `RoseController.decide`).
Both are wired up here and neither earned a place in the figure.

**Scheduling.** Bandit and FIFO gave the same answer over five sweeps,
because the capacity decides the mix rather than the policy: 4 cpus and
`max_concurrent: 3` fit one 2-cpu learner and two 1-cpu ones and nothing else,
so both spent the allocation the same way in every run. More capacity would
give the policy a real choice, but it would also remove the contention the
goal campaign depends on.

**Cancellation.** `CostCancelRule` stops a learner that is no longer
improving. The learners that waste the allocation here do improve, just too
slowly to reach the threshold, so they never look stalled — while
`algo_select` reports nothing until it finishes, and silence looks the same as
stalling. It cancelled the silent one every time and the slow ones never. The
peer-relative rule (`--cancel`) compares a learner against the others at the
same iteration and does pick the right ones, but each replacement starts at
the beginning of the curve, so the allocation bought the same science either
way.

Both are real features with real uses. Neither pays on a campaign whose
learners are cheap, similar, and improve monotonically, which is the useful
thing to know before enabling them on a campaign of your own.

## Reading the summary

The campaign writes its summary to a file as well as the log (`summary_path`
in the campaign YAML, or `--summary`): a directory gets
`<campaign>_summary.txt`. On a cluster that file is what a run has left when
its log is gone.

`get_summary()` reports `succeeded` (learners that finished with rc 0),
`completed` / `cancelled` / `failed` per type, and `converged` (learners whose
surrogate reached the threshold).

**`converged` can exceed `succeeded`, and that is correct** — `succeeded` is
who finished, `converged` is who got the science done. A `goal` run, as
logged:

```
exit_reason=goals_satisfied
succeeded=0   cancelled={'sequential_al': 2, 'parallel_al': 1}
converged=1
best_mse_by_type={'sequential_al': 0.00261, 'parallel_al': 0.00034}
```

A `parallel_al` learner reported 0.00034, under the threshold, so all three
running learners were cancelled and none finished. Nothing succeeded; the
science was done. A run with no goal ends on `spending_limit` instead, where
`succeeded` and `cancelled` describe how the allocation ran out rather than
the science — read `converged` and `best_mse`.

## The task scripts

`tasks/` holds the four scripts ROSE runs — `sim.py`, `train.py`, `active.py`,
`check_mse.py` — a self-contained stand-in for a real simulation campaign.
Four things about them are load-bearing:

* **`sim.py` creates the starting sample once per learner.** ROSE calls the
  simulation task every iteration, so drawing `n_labeled` fresh points each
  time would discard whatever active learning has selected — and nothing
  would error.
* **`check_mse.py` prints a bare float and nothing else.** ROSE reads the
  criterion task's stdout as the metric (`float(stop_task_result)` in
  `rose/learner.py`). A label or a second line breaks the learner.
* **Every script takes `--workdir`.** They chain through pickle files
  (`sim_output.pkl` → `train_output.pkl` → `acl_output.pkl`), so each workflow
  — and each learner inside a parallel workflow — needs its own directory.
* **The response is a steep front**, `tanh(12·(mean(x) − 0.5))`. Against a
  smooth one, random sampling is already near-optimal and no strategy can
  beat it. Which strategy wins here is a property of this stand-in, not a
  claim about strategies in general.

## Execution backends

`--engine concurrent` (the default) runs tasks in this process's working
directory, which is what the `--workdir` chaining assumes. `--engine dragon`
is the Delta configuration.

## Files

| | |
|---|---|
| `run_campaign.py` | CLI, spec assembly, the three modes |
| `workflows.py` | one workflow per ROSE learner class; score emission, cancellation |
| `controller.py` | modes, goals, cancel rules, the bandit's reward, summary |
| `config.py` | YAML-backed configuration and the task command lines |
| `campaign_configs/` | `global.yaml`, `campaign.yaml` (local), `campaign_hpc.yaml` (Delta) |
| `tasks/` | the four ROSE task scripts |
| `run_experiments.sh` | the three campaigns, repeated, then the figure |
| `plot_results.py` | the two-panel chart, from `results/*.json` |
| `delta_env_setup.sh`, `delta_sbatch.sh` | Delta environment and job script |

`runs/` (learner state), `results/` (one JSON per run) and `logs/` are
generated and git-ignored; `figures/` is committed.
