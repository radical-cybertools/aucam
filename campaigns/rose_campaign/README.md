# ROSE campaign

Three surrogates on one allocation: what AuCaM adds to ROSE.

[ROSE](https://github.com/radical-cybertools/ROSE) runs **learners**: it
builds a surrogate by active learning, deciding what to simulate next, and
stops a learner once its criterion — the surrogate's error — is under a bar.
It can run several learners side by side (`ParallelActiveLearner`) and stop
them all once one succeeds.

AuCaM runs the **campaign** those learners belong to. Here the campaign must
deliver a validated surrogate for each of three targets, on one fixed set of
cpus, as soon as possible — and nobody knows in advance which strategy each
target needs. What ROSE cannot do on its own, and AuCaM does:

- **compare learners while they run and kill those far behind**, on a signal
  ROSE does not compute — each learner's improvement rate;
- **move cpus to the most promising learners** with a scheduler that learns
  which ones they are, and from targets that are done to targets that are not;
- **validate each surrogate** on fresh data as a separate stage, alongside
  the learners.

![Three validated surrogates on one allocation](figures/experiments.png)

## The campaign

Three targets, each with its own bar, and three acquisition strategies
(`random`, `coverage`, `uncertainty`). How fast each strategy learns each
target, at one cpu (10 simulations per iteration):

| target | bar (MSE) | `random` | `coverage` | `uncertainty` |
|---|---|---|---|---|
| smooth | 5e-4 | 6 iterations | 9 | 14 |
| front | 5e-4 | 12 | 18 | 7 |
| steep | 2.5e-4 | never | never | 7 |

No strategy is the best everywhere, and on the steep target two of the three
never get there. That is the pattern scikit-learn k-NN learners showed on
these three responses in an earlier version of this campaign (in git
history); here each (target, strategy) follows a **learning curve**
(`mock_learner.py`), so learners of one type behave the same from run to run:

- **error falls with the simulations run**, levelling off at a floor — above
  the bar for the two that never get there;
- **more cpus, more simulations per iteration in the same time**: an
  iteration simulates `10 × cpus` points side by side in 5 s, so a learner
  given more cpus moves down its curve faster;
- **ROSE's criterion reads the error with a little noise** (3%, lognormal),
  as a criterion scored on a finite set does, so a learner can stop on a
  lucky pass; the validation stage reads the true error. At this noise, 9%
  of learners that pass the criterion would fail validation — the one in ten
  the k-NN learners showed.

The learners are real ROSE `SequentialActiveLearner`s (in the campaign) and
a `ParallelActiveLearner` (in the baseline); only their tasks are mocked, as
in-process Python functions, so an iteration costs its 5 s of simulation and
nothing else, in every arm.

## What AuCaM does

Each learner — one per (target, strategy), nine in all — runs in **slices**
of 2, then 3 iterations; after a slice it ends and reports, and its next
slice continues from its data. Between slices AuCaM decides who runs, how
big, and who stops (`controller.py`). Each open target's share of the cpus is
the capacity over the targets still open, so a delivered target's cpus go to
the others.

| policy | who gets the cpus | who stops |
|---|---|---|
| **controller** | an equal part of the target's share each | **the controller kills** learners far behind |
| **bandit** | **AuCaM's bandit** picks among slices that ask for more than fits | nobody: a poor learner just loses the race for cpus |
| **both** | the bandit | the controller |

- **The controller's kill.** Every learner reports its **improvement rate**
  — decades of error per 100 simulations, from its own best-so-far curve —
  which ROSE does not compute. After every learner on a target has run 2
  iterations at the same size, the controller projects how many more
  simulations each needs to reach the bar and kills those needing more than
  twice the best one's. A learner levelling off above the bar projects to
  never and goes first.
- **The bandit.** After a first slice at an equal size — so it has a result
  from every learner, gathered at once — each learner asks for its target's
  whole share, three times what fits, and AuCaM's `BanditSchedulingPolicy`
  picks which slices run. Each (target, strategy) is an arm, rewarded by
  how much of the way to its target's bar a slice covered per cpu-hour.
- **Validation, alongside.** A slice that meets ROSE's criterion releases a
  validation of its surrogate (`WorkflowDependency`); the other learners carry
  on. If it passes, the target's goal is met: its learners are cancelled and
  its queued slices dropped. If it fails, that learner continues with a
  stricter criterion.
- **The end.** One `Goal` per target — a validated surrogate under its bar;
  the campaign ends when all three are met.

AuCaM features used: `BanditSchedulingPolicy` with a custom reward;
`LaunchRequest` with per-slice `resources`, `spending_limit` and `context`;
`PolicyResult` cancellations with reasons and `cancel_queued`;
`WorkflowDependency`; one `Goal` per target with `workflows=` and
`source="recorded"`; shared `capacity`; spending accounting.

## The experiment

Four arms, the same targets, learners and capacity (6 cpus):

| arm | what it is |
|---|---|
| **parallel** | ROSE alone: a `ParallelActiveLearner` per target, one learner per strategy, on an equal static 2 cpus per target (the best static split), stopped as soon as one converges — ROSE doing everything it can |
| **controller** / **bandit** / **both** | AuCaM steering single ROSE learners across all three targets |
| **oracle** | ROSE told the answer in advance: per target, only the strategy that is best in hindsight, on all 2 of its cpus. Not a competitor — nobody knows that before running — but the bound on what any campaign could reach |

Every arm's surrogates are scored by the same validation; a target counts
as delivered only if its surrogate passes. Repeat *i* uses seed *i* in every
arm. It sets the order the targets start in, and the criterion's noise:
a draw depends only on the seed, the target, the strategy and the points
labelled, so every arm sees the same measurements for the same learner.

## The results

Five repeats of each arm, mean ± one standard deviation
(`python summarize_results.py`):

| | ROSE alone | controller | bandit | **both** | *oracle (bound)* |
|---|---|---|---|---|---|
| targets delivered | 15/15 | 15/15 | 15/15 | 15/15 | *15/15* |
| time to all three, s | 58 ± 2 | 39 ± 5 (−33%) | 40 ± 8 (−31%) | **35 ± 6 (−40%)** | *26* |
| cpu-hours | 0.083 ± 0.002 | 0.052 ± 0.004 (−37%) | 0.058 ± 0.011 (−30%) | **0.047 ± 0.005 (−43%)** | *0.031* |
| simulations | 876 ± 22 | 621 ± 26 | 663 ± 72 | **597 ± 42** | *310* |

Every AuCaM policy finished before ROSE alone in every repeat: its slowest
run (47 s) is faster than ROSE's fastest (57 s). A sweep on a laptop with
more cores gave the same picture (ROSE 57 s; controller 41, bandit 44, both
35; oracle 26).

- **The controller** saves the most compute on its own. After the first
  slice it kept one learner per target in every repeat: the one projected to
  get there first. It killed the rest, including, on the steep target,
  `random` and `coverage`, which never get there. Their cpus went to the
  survivors.
- **The bandit** is about as fast on its own (40 s against 39 s, within the
  spread) without killing anything, but varies more from run to run: it puts the cpus where the error falls
  fastest, so the best learner on each target runs big batches.
- **Both** combine: the controller removes the hopeless, the bandit
  concentrates the cpus on what is left — fastest and cheapest.
- **Against the oracle**, ROSE not knowing the best strategy takes 58 s and
  ROSE knowing it 26 s. AuCaM's `both` takes 35 s: it recovers 23 of those
  32 seconds — about 70% of what knowing in advance is worth — by finding
  out while it runs. The rest is the price of finding out: every strategy
  gets a first slice, and slices are re-decided rather than run straight
  through.

## Could ROSE do this itself?

Not with what ROSE provides. From ROSE's code (`rose/`), what each of the
campaign's improvements would need:

| what AuCaM does here | in ROSE? | what a ROSE user would have to write |
|---|---|---|
| **kill one learner that is behind, keep the others** | No. `ParallelActiveLearner` (and `ParallelUQLearner`) creates its learners internally and does not expose them; its `stop()` ends all of them | run each `SequentialActiveLearner` in their own asyncio code, compare them, and `stop()` the losers |
| **the signal to kill on** — improvement rate, simulations still needed | No. ROSE checks a metric against a threshold, per learner; it keeps the history (`get_metric_results`) but never compares learners | compute it from that history |
| **give more resources to a promising learner** | No. A task's resources (`num_gpus`, `ranks`, ...) are fixed when it is decorated; `TaskConfig` carries only `args` and `kwargs`. `set_next_config` changes a running learner's arguments (a batch size, say), not the resources its tasks run on, and only on a learner one holds | start new learners with other resources, and track who holds what |
| **a scheduler that learns which learner should run next** | No. There is no scheduler, queue, priority or bandit in ROSE | write one |
| **one capacity shared across targets**, freed cpus moving to open targets | No. ROSE has no notion of capacity or budget; each learner group gets what it is started with | write the accounting |
| **validation as its own stage; a goal per target** | No. Only each learner's stop criterion (and, in stream mode, an `on_model_ready` callback); no dependencies between kinds of work, no goals across learners | write it into the loop |

What ROSE does give — `stop()` on a learner one holds, `set_next_config`
between iterations, iteration schedules fixed in advance, streams, trackers,
remote HPC launch — are building blocks for one learner. None of them
decides across learners.

So the baseline here is ROSE with everything it offers for this problem: a
`ParallelActiveLearner` per target with the early stop, on the best static
split of the cpus. `AlgorithmSelector` would do worse: it runs every
strategy to its criterion or `max_iter` before picking one, and on the steep
target two strategies never get there. A ROSE user could write everything in
the table above around ROSE's learners — and would have written a campaign
manager.

## What this does not show

- **The learners are mocks.** The curves are set to reproduce the pattern
  real k-NN learners showed on these responses, with consistent behaviour
  per type, and the simulation cost is a fixed time per batch. How much a
  real campaign saves depends on how different its strategies are and how
  its simulations scale with cpus.
- **The decisions are this campaign's rules** (`controller.py`), not
  something AuCaM learns, apart from the bandit. AuCaM supplies the
  mechanisms — the bandit, per-launch resources, cancelling, dependencies,
  goals per target, shared capacity — and the controller decides with them.
- **No validation failed in this sweep**, so the recovery path (a stricter
  criterion after a failed validation) is exercised by the code but not by
  these numbers.

## AuCaM pitfalls found on the way

- **The bandit learns only from requests by `"policy_agent"`.** AuCaM feeds a
  finished workflow's reward to the bandit only when its `LaunchRequest`
  came from the default requester; a controller that names its requests
  anything else leaves the bandit choosing blind, with no warning.
- **A learned spending limit ignores the resources.** After three finished
  workflows of a type, AuCaM learns a spending limit from their cost; a
  later workflow of that type given more cpus hits it early and is
  cancelled. The campaign passes a limit sized to each slice.
- **Goals that share a metric name warn about each other** every cycle
  ("this goal cannot be reached"); each target's goal reads its own metric.
- **The default thread pool is small.** AuCaM's default concurrent backend
  runs in-process tasks on Python's default `ThreadPoolExecutor`: cores + 4
  threads. With more tasks waiting at once than that, they queue — and the
  arm running the most learners at once is slowed the most. On a 2-core
  machine this made ROSE alone a third slower than it is (79 s, not 58 s); `run_campaign.py`
  gives the backend `task_threads` (64) threads.

## The setup

| | | why |
|---|---|---|
| `capacity` | 6 cpus | 2 per target for the baseline's static split |
| `batch_per_cpu`, `sim_seconds` | 10, 5 s | more cpus, more simulations in the same time |
| `criterion_noise` | 0.03 | 9% of criterion passes fail validation, as with k-NN |
| `slice_iterations` | 2, 3, 3 | short, so AuCaM can redecide often |
| `kill_after`, `kill_factor` | 2, 2.0 | kill after each learner's first slice, at equal sizes |
| `exploration`, `reward_scale` | 0.5, 30 | the bandit's UCB constant and reward scale |

**Score polarity.** ROSE's criterion is MSE, where lower is better; AuCaM
reads a score as higher-is-better. The workflows emit `score = -log10(mse)`
and the raw values under `metrics`. *Read goals off the metric, never off the
score.*

## Running it

ROSE alongside AuCaM:

```bash
pip install -e /path/to/ROSE
pip install matplotlib

REPEATS=5 ./run_experiments.sh    # the four arms and the oracle, then the figure (~25 min)
python summarize_results.py       # the numbers above
python plot_results.py            # redraw without re-running
```

One arm on its own: `python run_campaign.py --mode parallel`, or
`python run_campaign.py --policy controller` (or `bandit`, `both`), or
`python run_campaign.py --mode oracle`.

Options: `--seed` (target order and noise; the same in every mode), `--name`,
`--results-out` (this run's JSON), `--summary` (a file or directory; `''` to
skip), `--checkpoint-dir` (write checkpoints there; rerunning with the same
`--name` resumes from it), `--telemetry-dir` (needs
`pip install "aucam[telemetry]"`), `-v`, `--global-config` and
`--campaign-config` (other YAML files), `--hpc` (`campaign_hpc.yaml`).

`--engine dragon` is the Delta configuration: set `--account` in
`delta_sbatch.sh` and `sbatch` it; `delta_env_setup.sh` exports
`ROSE_RUN_DIR`, which `campaign_hpc.yaml` expands. **Not yet tested**: the
learners' tasks are in-process Python functions, which Dragon runs in its
own processes, so they must be able to import this directory and reach
`ROSE_RUN_DIR`.

## Files

| | |
|---|---|
| `run_campaign.py` | CLI and the spec for each arm |
| `controller.py` | the campaign's controller (the three policies) and the baseline's bookkeeping |
| `workflows.py` | the ROSE learner slice, the validator, the ROSE baseline |
| `mock_learner.py` | the learning curves |
| `config.py`, `campaign_configs/` | YAML-backed configuration |
| `run_experiments.sh`, `plot_results.py`, `summarize_results.py` | the sweep, the figure, the numbers |
| `delta_env_setup.sh`, `delta_sbatch.sh` | Delta environment and job script |

`runs/`, `results/` and `logs/` are generated and git-ignored; `figures/` is
committed.
