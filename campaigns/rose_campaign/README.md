# ROSE campaign

Six surrogates on one allocation: what AuCaM adds to ROSE.

[ROSE](https://github.com/radical-cybertools/ROSE) runs **learners**: it
builds a surrogate by active learning, deciding what to simulate next, and
stops a learner once its criterion — the surrogate's error — is under a bar.
It can run several learners side by side (`ParallelActiveLearner`), and the
script driving them can stop them all once one succeeds.

AuCaM runs the **campaign** around those learners. Here the campaign must
build six surrogates — six **targets**, each its own model with its own
error bar — on one allocation of 12 cpus, as fast as possible. Each target
can be learned with six acquisition strategies, and nobody knows in advance
which work on which target, so every (target, strategy) pair gets its own
learner: 6 × 6 = **36 learners** sharing 12 cpus, in both experiments.
AuCaM adds two things ROSE does not do:

- **Move cpus to where they finish the campaign soonest.** All six targets
  share the 12 cpus, and AuCaM re-divides them every few iterations: the
  bandit gives more to learners that progress and fewer to the rest, the
  controller stops learners whose error trend levels off above the bar
  (always keeping one per target), and a delivered target's cpus go to the
  targets still open. In ROSE, each learner keeps the cpus it starts with.
- **Validate only learners that have really converged.** With ROSE alone, a
  learner is sent to validation the moment one noisy reading dips under the
  bar, as ROSE's criterion works, and many fail. AuCaM waits until the
  learner's trend is under the bar too, so almost every validation passes.

**Three codebases meet here**, so every name below is attributed on first use:

| | what it is | names it owns |
|---|---|---|
| ROSE | the active-learning framework being run | `ParallelActiveLearner`, `SequentialActiveLearner`, `AlgorithmSelector`, `LearnerConfig`, `TaskConfig` |
| AuCaM | the manager around it | `BanditSchedulingPolicy`, `CampaignDecision`, `WorkflowReporter`, `Goal`, `policy_interval_s` |
| this directory | the glue between them | `kill_after`, `kill_span`, `kill_margin`, `slice_iterations`, `rank_weights`, `reward_scale`, the six strategy names, and every `*.py` here |

One name is used twice, and the two are worth separating. `rose` as an import
— `from rose import LearnerConfig` — is the framework. `rose` as a config
section — `cfg.rose.max_iter`, `rose.batch_per_cpu` — is this directory's own
`RoseConfig` in `config.py`, holding the knobs that drive the mock learners. A
setting written `rose.something` is ours, not ROSE's.

**Is this algorithm selection?** Partly, and on purpose. The controller's
stopping rule does what ROSE's `AlgorithmSelector` is for — narrowing each
target down to the strategies that work — only earlier, from each learner's
trend, instead of running every strategy to the end and picking one
afterwards. That is the *controller* arm of the experiment.

AuCaM goes further than selection in two ways. It never has to bet on one
strategy: every learner that is not stopped keeps running, and the bandit
shifts cpus towards those making progress — and back, if a leader stalls.
And it shares cpus across targets: when a target is delivered, its cpus go
to the targets still open. The results show how much each part is worth: on
its own, the selection part is the smallest.

![Six validated surrogates on one allocation](figures/experiments.png)

## The campaign

Six targets, each with its own bar, and six acquisition strategies
(`random`, `coverage`, `uncertainty`, `greedy`, `qbc`, `hybrid`). On every
target, in a different order of strategies (`campaign_configs/campaign.yaml`):

| part | how it learns, at one cpu (10 simulations per iteration) |
|---|---|
| two that get there | in 20 and 32 iterations, before stalls |
| two hopeless ones | level off at 1.5× and 2× the bar |
| two deceptive ones | faster than the best at first, then level off at 1.2× and 1.3× the bar |

Each (target, strategy) follows a **learning curve** (`mock_learner.py`), the
same in both experiments:

- **error falls with the simulations run**, along a stretched exponential
  that levels off at a floor — above the bar for the hopeless and the
  deceptive;
- **stalls**: learners sometimes stop improving for a while, then resume,
  as real ones do; every arm meets the same stalls;
- **more cpus, more simulations per iteration in the same time**: an
  iteration simulates `10 × cpus` points side by side in 5 s;
- **ROSE's criterion reads the error with a little noise** (3%, lognormal),
  as a criterion scored on a finite set does, so a learner can stop on a
  lucky pass; the validation stage reads the true error.

The controller never sees these curves: it judges each learner only from
the errors it reports, as it would with real learners.

The learners are real ROSE learners; only their tasks are mocked, as
in-process Python functions (`rose_tasks.py`), so an iteration costs its 5 s
of simulation in every arm.

## ROSE alone: the baseline

`run_rose_baseline.py` runs the campaign the way a user did before AuCaM,
with ROSE and its engine only — it does not import AuCaM. It runs the same
36 learners: one `ParallelActiveLearner` per target, each holding that
target's six learners, one per strategy. Every target gets a fixed 2 of the
12 cpus, split evenly among its six learners, for the whole run. When a
learner's error is under its threshold, its surrogate is validated in the
background while the target's learners keep running. If it passes, the
target is done and its learners stop; if it fails, that learner continues
with a stricter threshold.

We use `ParallelActiveLearner` rather than `AlgorithmSelector` because it is
the stronger baseline: `AlgorithmSelector` waits for every strategy to
finish (here, the hopeless ones run to `max_iter`) before picking one.

## What AuCaM does

`run_campaign.py`. Each learner runs in **slices** of 2, then 3 iterations;
after a slice it ends and reports, and its next slice continues from its
data. A target's learners run their slices together, in **rounds**, and
between rounds AuCaM decides how many cpus each gets and who stops
(`controller.py`). The cpus are split in two steps:

1. **Between targets**, equally: each open target gets the capacity over the
   number of targets still open, so a delivered target's cpus go to the
   others.
2. **Within a target**, between its learners, by the policy below.

| policy | who gets the cpus | who stops |
|---|---|---|
| **controller** | an equal part of its target's cpus each | **the controller kills** learners whose curve levels off above the bar |
| **bandit** | **the bandit** splits each target's cpus among that target's learners, by its ranking of them | nobody: a poor learner keeps a sliver |
| **both** | the bandit | the controller |

- **The controller** predicts, from a learner's errors so far, the lowest
  error it can ever reach. If that is above the bar, it stops the learner.
- **The bandit** (`ranked_bandit.py`) learns which learners improve fastest
  and gives them most of their target's cpus; the others keep a little.
- **Both.** The bandit is fooled at first by deceptive learners, which start
  fast; the controller stops most of them, and their cpus go to learners
  that can reach the bar.
- **Validation.** When a learner's error and its trend are both under its
  threshold (the bar, or stricter after a failed check), its surrogate is
  checked on fresh data. If it passes, the target is done; if not, that
  learner carries on with a stricter threshold.
- **The end.** One `Goal` per target — a validated surrogate under its bar;
  the campaign ends when all six are met.

### How the bandit speeds up the campaign

Each target's cpus are shared by its six learners, and only one of them has
to reach the bar. Split equally, the learner that will win gets a sixth of
the cpus. The bandit (`ranked_bandit.py`) watches how much each learner
improves per simulation and, every round, splits the target's cpus by rank:
about half to the best, a quarter to the next, and a little to each of the
rest. So the likely winner runs bigger batches and gets there sooner, while
a learner that was underrated, or a leader that stalls, can still change
places.

It is written for this campaign as a subclass of AuCaM's
`BanditSchedulingPolicy`, about sixty lines of code; nothing in AuCaM
changed.

What the campaign uses from AuCaM: its bandit scheduler, extended to set
each slice's cpus by rank; stopping a running learner; launching a
validation when a slice converges; a goal per target; and one shared pool
of cpus with cost accounting.

## The experiment

Four arms, the same targets, learners and capacity (12 cpus):

| arm | what it is |
|---|---|
| **ROSE alone** | `run_rose_baseline.py`, above |
| **controller** / **bandit** / **both** | `run_campaign.py --policy …`: AuCaM steering the same 36 learners |

Both use all 12 cpus for learners. A validation in the campaign runs on the
cpus of the slice that has just converged, so none are held back for it.

Every arm's surrogates are scored by the same validation; a target counts as
delivered only if its surrogate passes. Repeat *i* uses seed *i* in every
arm: the criterion's noise and the stalls depend only on the seed, the
target, the strategy and the points labelled, so every arm sees the same
learners.

## The results

Five repeats of each arm, mean ± one standard deviation
(`python summarize_results.py`); the change against ROSE alone in brackets:

| | ROSE alone | controller | bandit | **both** |
|---|---|---|---|---|
| targets delivered | 30/30 | 30/30 | 30/30 | 30/30 |
| time to all six, s | 492 ± 45 | 406 ± 42 (−17%) | 275 ± 44 (−44%) | **255 ± 27 (−48%)** |
| cpu-hours | 1.34 ± 0.09 | 1.28 ± 0.14 (−5%) | 0.87 ± 0.15 (−35%) | **0.79 ± 0.10 (−41%)** |
| simulations run | 8559 ± 597 | 9372 ± 963 (+9%) | 7447 ± 1029 (−13%) | **6761 ± 663 (−21%)** |
| … by the learners that delivered | 1432 | 1713 | 1840 | 1822 |
| … wasted | 7127 ± 498 | 7659 ± 784 (+7%) | 5607 ± 733 (−21%) | **4939 ± 450 (−31%)** |
| validations failed | 12 of 42 | 1 of 31 | 0 of 30 | 0 of 30 |

**The winning learners do about the same work in every arm**: some 1,400–1,900
simulations, all six targets together — what it takes to reach the bars.
(Winners in the campaign run a little more, as with more cpus they label
larger batches and pass the bar by more points.) Where the arms differ is
everything else: the **wasted** simulations, run by every learner other than
the one whose surrogate was delivered — the hopeless, the deceptive, and the
runner-up, a good learner that lost the race. The figure stacks the two.

Controller + bandit wasted the fewest simulations in every repeat, and was the
fastest arm on the fewest cpu-hours in four of the five; in the fourth the
bandit alone led on both. Every bandit and controller + bandit run
(slowest: 329 s) finished before every ROSE-alone run (fastest: 450 s).

- **The controller alone** is the algorithm-selection part, and it buys
  little: 17% of the time, 5% of the cpu-hours. It kills 8 of the 24
  useless learners per run — over half of the deceptive ones (33 of 60 over
  five runs), few of the hopeless ones (8 of 60), which approach their floor too
  slowly for its curve fit to judge — and splits each target's cpus equally
  among the rest. It is faster than ROSE alone because no cpu is ever idle:
  ROSE leaves a delivered target's cpus unused, the campaign moves them to
  the targets still open. But most of them go to learners that will never
  deliver, which is why it wastes *more* simulations than ROSE alone. The
  Over the ten runs it made 82 kills, every one of them on a learner that
  never reaches its target's bar. An earlier sweep, before the cpus were split
  by rank as they are now, had two kills land on strategies that do reach the
  bar in other runs; giving the lower-ranked learners a little more leaves
  enough of a curve for the fit to tell the two apart.
- **The bandit** is most of the win. It gives each target's cpus to the
  learners making progress — about two fifths to the best — so the useless
  ones run on slivers.
- **Controller + bandit** is 7% faster than the bandit alone, with 9% fewer
  cpu-hours and 12% fewer simulations wasted — a margin still inside the
  scatter between repeats, and the bandit alone was ahead on time and
  cpu-hours in one of the five. The bandit alone is fooled by
  the deceptive learners: they start fastest, and it gives them 41% of all
  cpu time. The controller stops most of them, but late — it needs enough of
  a learner's errors to see it level off, so by then the learner has used
  much of its cpu time. With both, deceptive learners still get 36%, and the
  hopeless ones, which the controller rarely catches, still get about a
  quarter, as with the bandit alone.
- **Fewer false alarms.** Each error reading has a little noise. A learner
  whose true error is just above the bar gets a reading every iteration, and
  sooner or later one dips under the bar by chance; it is sent to
  validation, and fails. ROSE alone acts on that one reading: 12 of its 42
  validations failed (29%). The campaign does not send a learner on a
  reading alone: the trend of all its readings, where the noise averages
  out, must be under the bar too, and a lucky reading cannot fake that. 1 of
  its 91 validations failed (1%). Validation catches every lucky call, so
  every surrogate delivered, in both experiments, is really under its bar.
  A false alarm costs a check, and leaves that learner with a stricter
  threshold: it must then go further under the bar than it needed to.

## Could ROSE do this itself?

Not out of the box. From ROSE's code (`rose/`), what each of the
campaign's improvements would need:

| what AuCaM does here | in ROSE? | what the script around ROSE would have to do |
|---|---|---|
| **give up on a learner that will never get there**, and keep the others | Not built in. ROSE's criterion stops a learner when it *succeeds* — its error is under the bar — and a learner has only one. Nothing in ROSE gives up on a learner that never will succeed: it runs until another learner on its target does, or to `max_iter` | predict where each learner's error levels off, and stop it if that is above the bar |
| **give more cpus to promising learners, fewer to the others** | No. A learner's resources are fixed when it starts, and nothing in ROSE decides who deserves more: no scheduler, priority or bandit | rerun learners with other resources, and a rule — here a bandit — for who gets how many |
| **share the cpus across targets**: when a target is delivered, its cpus go to the targets still open | No. Each learner group keeps the cpus it starts with; when the baseline stops a delivered target's learners, their cpus sit idle | track the cpus, and restart the other targets' learners with more |

## The setup

| | | why |
|---|---|---|
| `capacity` | 12 cpus | 2 per target for ROSE alone's static split; 36 learners, so the campaign must choose |
| `batch_per_cpu`, `sim_seconds` | 10, 5 s | an iteration runs 10 simulations per cpu, side by side, and takes 5 s whatever the number: a learner on 2 cpus labels 20 points per iteration, one on 0.1 cpu labels 1 |
| `criterion_noise` | 0.03 | a learner can stop on a lucky pass |
| `max_iter` | 250 | ROSE alone's learners never run out |
| `stalls`, `stall_length`, `stall_within` | 2, 30–90, 250 | up to two stalls per learner, in its first 250 points |
| `slice_iterations` | 2, 3, 3 | short, so AuCaM can redecide often |
| `kill_after`, `kill_span`, `kill_margin` | 6, 3.0, 1.1 | fit a floor only to enough curve |
| `rank_weights` | 0.6, 0.25, 0.1, 0.05 | the bandit's split of a target's cpus |
| `exploration`, `reward_scale` | 0.5, 0.5 | the bandit's UCB constant and reward scale (per 100 simulations) |
| `task_threads` | 64 | threads for in-process tasks, in both scripts: Python's default pool (cores + 4, at most 32) would make tasks queue, slowing most the arm that runs the most learners at once |

**Score polarity.** ROSE's criterion is MSE, where lower is better; AuCaM
reads a score as higher-is-better. The workflows emit `score = -log10(mse)`
and the raw values under `metrics`. *Read goals off the metric, never off the
score.*

## Running it

ROSE alongside AuCaM:

```bash
pip install -e /path/to/ROSE
pip install matplotlib

REPEATS=5 ./run_experiments.sh    # the four arms, then the figure (~110 min)
KEEP_RESULTS=1 ARMS="controller bandit both" ./run_experiments.sh
                                  # rerun some arms, keeping the others' results
python summarize_results.py       # the numbers above
python plot_results.py            # redraw without re-running
```

The figures are redrawn only when `results/` holds at least three runs of every arm
they show, so a spot check, or a sweep of some arms, leaves the committed ones alone.
`FIGURES=1` draws anyway, `FIGURES=0` never does.

One arm on its own: `python run_rose_baseline.py --seed 1`, or
`python run_campaign.py --policy both --seed 1` (or `controller`, `bandit`).

Options of `run_campaign.py`: `--policy`, `--seed` (the criterion's noise,
the stalls, and the order targets launch in), `--name`, `--results-out`
(this run's JSON), `--summary` (a file, or a directory with a trailing `/`;
`''` to skip; default `summaries/`), `--checkpoint-dir` (write checkpoints
there; rerunning with the same `--name` resumes from it), `--telemetry-dir`
(needs `pip install "aucam[telemetry]"`), `-v`, `--global-config` and
`--campaign-config` (other YAML files), `--hpc` (`campaign_hpc.yaml`),
`--engine`. `run_rose_baseline.py` takes `--seed`, `--name`,
`--results-out`, `--hpc`, `--campaign-config`, `--global-config`, `--engine`
and `-v`.

`--engine dragon` is the Delta configuration: set `--account` in
`delta_sbatch.sh`, export `WORK_DIR`, and `sbatch` it from this folder
(`SCRIPT=run_rose_baseline.py` for the baseline); `delta_env_setup.sh` exports
`ROSE_RUN_DIR` (`$WORK_DIR/rose-campaign/runs` unless you set it), which
`campaign_hpc.yaml` expands. The learners' tasks are in-process Python
functions, which Dragon runs in its own processes, so they must be able to
import this directory and reach `ROSE_RUN_DIR`. Tested on one node: a campaign
delivered all six targets in about 6 minutes, and one stopped part-way went on
from its checkpoint and delivered them too.

## Files

| | |
|---|---|
| **ROSE alone** | |
| `run_rose_baseline.py` | the baseline: ROSE and its engine, no AuCaM |
| **AuCaM** | |
| `run_campaign.py` | CLI and the campaign's spec |
| `controller.py` | the campaign's controller: slices, kills, validations, goals |
| `ranked_bandit.py` | the scheduling policy: UCB bandit that sizes the slices |
| `workflows.py` | the learner slice and the validator, as AuCaM workflows |
| **shared** | |
| `rose_tasks.py` | ROSE's tasks on the mock, and the validation |
| `mock_learner.py` | the learning curves |
| `config.py`, `campaign_configs/` | YAML-backed configuration, read by both |
| `run_experiments.sh`, `plot_results.py`, `summarize_results.py` | the sweep, the figure, the numbers |
| `delta_env_setup.sh`, `delta_sbatch.sh` | Delta environment and job script |

`runs/`, `results/`, `logs/` and `summaries/` (AuCaM's end-of-campaign
summaries) are generated and git-ignored; `figures/` is committed.
