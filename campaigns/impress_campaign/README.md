# IMPRESS AuCaM Campaign

Runs repeated IMPRESS-A protein-binding design campaigns under AuCaM supervision.
Each AuCaM *workflow instance* is one full IMPRESS-A run: plan → score → Pareto
front. AuCaM enforces a per-workflow CPU + GPU budget, tracks live scores, and
decides when to stop.

## Quick start

```bash
# Local dev — mock tools, finishes in seconds, no GPU needed
export WORK_DIR=<your_work_dir>
cd $WORK_DIR/aucam/campaigns/impress_campaign

python run_campaign.py \
    --spec $WORK_DIR/IMPRESS/agent/campaigns/mock-small-molecule-binding.yaml

# Delta HPC
export IMPRESS_SPEC=$WORK_DIR/IMPRESS/agent/campaigns/delta-small-molecule-smoke.yaml
sbatch delta_sbatch.sh
```

---

## Files

| File | Purpose |
|---|---|
| `run_campaign.py` | Entry point — builds the AuCaM `CampaignSpec` and runs it (`--spec` for one type, `--multi-arm` for three) |
| `controller.py` | `ImpressController` (one type) and `MultiArmController` (three): goal tracking, live scores, cancel rules, the plots' telemetry |
| `quality.py` | Experiment 2: `QualityController`, which keeps a run while it pays and ends a good one with `FINISH`, and the bandit's good-design reward |
| `scheduler.py` | The policies the experiments compare — `bandit`, `throughput`, `fifo`, `even` — and `RecordingPolicy`, which writes which type was picked and when |
| `make_specs.py` | Writes the three arms' specs from IMPRESS's mock spec (see *The specs*) |
| `calibrate_borderline.sh` | Sweeps the middle arm's knob until it pays *sometimes* |
| `plot_results.py`, `plot_quality.py` | The figures, drawn from a run's telemetry (`--stats` prints each arm's hit rate instead) |
| `run_results_experiment.sh`, `run_quality_experiment.sh` | One experiment each: the steered campaign, its baselines, then the figures |
| `config.py` | Dataclasses + YAML loaders for `GlobalConfig` / `CampaignConfig` |
| `campaign_configs/campaign.yaml` | Campaign defaults (goal, budget, spending limits), used for a local run |
| `campaign_configs/campaign_multi_arm.yaml` | The experiments' campaign: three types, a node-sized allocation |
| `campaign_configs/campaign_hpc.yaml` | The single-type campaign for a Delta node — `delta_sbatch.sh` picks it when `SLURM_JOB_ID` is set |
| `campaign_configs/global.yaml` | Engine / telemetry defaults (the engine picks the launcher; the backends come from the IMPRESS spec) |
| `delta_env_setup.sh` | Create the VE on Delta (run once) |
| `delta_sbatch.sh` | Slurm job script |

---

## The two experiments

The quick-start run above answers "does it run". These two answer "do AuCaM's
mechanisms do what they claim, and which of them is doing the work" -- measured
from each run's own telemetry, against workflow types whose payoffs the specs
set deliberately so there is something to learn. On the mock tools both are
quick: four campaigns each, about 90 seconds for experiment 1 at `GOAL_N=30`
and about four minutes for experiment 2 (macOS, 2026-12-03). Each writes its
figures next to the telemetry they were drawn from.

```bash
pip install matplotlib               # the figures need it; the campaigns do not
python make_specs.py                 # the three arms, from IMPRESS's mock spec
./run_results_experiment.sh          # experiment 1 — 60 results (GOAL_N=30 for a shorter run)
./run_quality_experiment.sh          # experiment 2 — 60 good designs
```

Each script runs `make_specs.py` itself when `specs/` is missing, so the
second line is only there to show what happens.

**Experiment 1 — the same campaign and goal, steered and not.** Four runs:
the bandit with a cost-cancel rule, an even split with neither, and each
alone — a 2x2, so the two mechanisms can be told apart rather than only
measured together. `plot_results.py` then draws `figures/`:

| Figure | Question |
|---|---|
| `01_steering_vs_baseline.png` | Did steering reach the goal for less? |
| `02_bandit_learning.png` | Did the scheduler learn which type pays, and stop exploring? |
| `03_cancellation_savings.png` | What did cancelling in flight save, run by run? (skipped when nothing was cancelled mid-campaign) |
| `04_mechanisms.png` | Steering and cancelling separated: what is each worth, with and without the other? |

**Experiment 2 — *N* good designs, for the fewest GPU-hours.** A design is
good once its quality reaches a bar. IMPRESS keeps improving a run for as
long as it is allowed to, so `QualityController` decides every cycle whether
each run is worth its next one: a run whose design has reached the bar is
ended with `FINISH` — stopped early, but counted as a completion, not a
cancellation — and one that is not paying is cancelled. The bandit is
rewarded for good designs per GPU-hour. Four runs again (bandit or even
split, with the controller stopping runs or not), and `plot_quality.py`
draws `figures/quality/`.

### What they look like

Three of them, kept in `figures/` so this page has something to show. They
are from the run of 2026-12-03 (`GOAL_N=30`, mock tools) while the middle arm
was still being calibrated, so **the ratios will move** when it is; what each
figure says will not. A run overwrites them, along with the others it draws;
only the three below are committed.

![Steering vs baseline](figures/01_steering_vs_baseline.png)

*Experiment 1, figure 1. The same goal reached twice. The hatched part of
each bar is what went to runs that produced nothing -- the steered campaign
spends less and wastes a smaller share of it.*

![Steering and cancelling, separated](figures/04_mechanisms.png)

*Experiment 1, figure 4. The 2x2: what each mechanism is worth with and
without the other. Cancelling earns its keep on a campaign that keeps
launching a type that cannot pay; steer away from that type and there is
little left to catch.*

![What 30 good designs cost](figures/q3_cost_of_n_designs.png)

*Experiment 2, figure 3. The same 30 good designs, four ways. The orange
block is the GPU-hours spent improving a design after it was already good
enough -- which is what `FINISH` removes -- and the hatched block is runs
that never got there, which the cancel rule removes.*

Both scripts run on `campaign_configs/campaign_multi_arm.yaml`;
`campaign.yaml` stays the single-type local default.

**The specs.** The arms differ in one knob of IMPRESS's mock spec,
`params.mock_rfd3_design.difficulty`, which that spec documents: 0.25 clears
every bar, 0.5 misses acceptance while keeping the pattern's trust, 0.8 goes
under the integrity floor. That is what gives the scheduler something to
learn — one type that pays, one that sometimes does, one that rarely does.
`make_specs.py` writes the six specs into `specs/` as a few-line edit of
`mock-small-molecule-binding.yaml` from the IMPRESS checkout (`$IMPRESS_DIR`,
or `--from`) -- `campaign_id`, `difficulty`, and for the middle arm
`diffusion_steps` -- keeping that file's thresholds, chain and comments; the
experiment-2 set also raises `target_front` and `max_cycles`, so a run keeps
improving its design until the controller stops it. They are generated rather
than committed, because IMPRESS owns the format and a copy here would go
stale; `--specs-dir` overrides.

**Calibrating the arms.** The middle arm is the one worth checking after a
change to IMPRESS or to the base spec. It has to pay *sometimes*: an arm that
never clears a bar is a second hopeless arm, and the scheduler then only has
to tell one live arm from two dead ones, which is a weaker thing to
demonstrate. One short run says where it sits:

```bash
python make_specs.py                      # or --borderline-steps 130, see below
GOAL_N=30 ./run_results_experiment.sh
python plot_results.py --stats --telemetry runs/even.jsonl
```

Read the **even-split** run, not the bandit's: the bandit starves the arm it
dislikes, which is exactly the arm being judged, so its sample is both small
and chosen. At `GOAL_N=30` the even split gives every arm about thirty runs.

```
arm                    launched finished cancelled  with a result   rate
Tractable                    30       30         0             30  100%
Borderline                   29       29         0              0    0%
Refractory                   29       28         1              0    0%
```

That is a dead middle arm: 0 of 29. `--stats` says so itself when a run is
too thin to judge -- fewer than ten completions of an arm and it tells you to
read the even-split run instead.

`difficulty` alone turned out to be close to a step: on 2026-12-03, 0.4
cleared every bar and 0.45 and 0.5 cleared none, over 29 runs each. So the
borderline arm keeps the 0.5 the base spec calls "a weak design" and is given
more sampling to compensate — `diffusion_steps: 110` against the base spec's
50, the knob that spec says "can pull a chain back over its bars after
difficulty has pushed it under". That is also what a scientist would do with
a hard target, and it makes the arm marginal by construction rather than by
bisection. `--borderline-steps` moves it: more steps, more often over the
bar. It is a wide knob too — 50 cleared nothing and 110 cleared everything on
2026-12-03 — so `./calibrate_borderline.sh` sweeps it, one even-split
campaign per value, and prints the arm's rate for each:

```
steps   borderline
   60   0 of 15 runs (0%)
   70   4 of 15 runs (27%)
   80   9 of 16 runs (56%)
   90  15 of 15 runs (100%)
```

(Illustrative numbers — run it to get yours.) Then
`python make_specs.py --borderline-steps 80`.

---

## Architecture

```
CampaignManager (AuCaM)
│
├── CampaignSpec
│   ├── BanditSchedulingPolicy   — picks which arm to launch next
│   ├── ImpressController        — goal check, score log, budget monitor
│   └── WorkflowConfig "impress" — one IMPRESS-A campaign as an async block
│
└── per policy cycle:
    ├── controller.observe()     — log budget burn, warn at 80%
    ├── controller.is_goal_reached() — stop when N completions done
    └── [SPEND] line             — AuCaM's own budget accounting
```

Each workflow instance wraps `impress_a.integrations.aucam.make_impress_worker()`,
which builds a fresh `CampaignManager` and runs IMPRESS-A's own inner loop.
AuCaM owns the outer lifecycle; IMPRESS-A owns the science.

---

## AuCaM mechanics — traced through the log

### 1. Startup and initial launch

```
[CM] Campaign impress-mock-small-molecule-binding: starting
[BANDIT]  budget_rem=100.0%  c_eff=1.414  arms={'impress': 'μ=nan'}
[SCHEDULER] LAUNCH impress id=...2eb88b94  requester=cm:init
    spending_limit={'cpu_hours': 4.0, 'gpu_hours': 4.0}
    resources={'cpus': 8.0, 'gpus': 1.0}
```

AuCaM fires the first workflow immediately at startup (`requester=cm:init`) without
waiting for the first policy cycle. The bandit shows `μ=nan` — no prior reward data
yet. `spending_limit` and `resources` come from `WorkflowConfig`, which
`impress_a.integrations.aucam.workflow_config()` builds from the IMPRESS offer.

### 2. IMPRESS runs the design chain

```
impress_a.aucam  fitted to the caller's grant {'cpus': 8.0, 'gpus': 1.0}:
                 concurrency=1 replicas=1
impress_a.runtime.executor  submitted r0001: {
    'l0_s0_mock_rfd3_design', 'l0_s1_mock_mpnn_design',
    'l0_s2_mock_packmin', 'l0_s3_mock_fastrelax',
    'l0_s4_mock_filter_shape', 'l0_s5_mock_boltz_predict'
} (trusted=True, estimate={'gpu_hours': 0.006, 'cpu_hours': 0.006})
impress_a.runtime.executor  reaped r0001: 6/6 tasks ok,
    cost={'gpu_hours': 0.006, 'cpu_hours': 0.006}
```

`_fit_resources()` in `impress_a.aucam` sizes IMPRESS concurrency to the GPU grant.
IMPRESS submits `r0001` (cycle 1 of its own inner loop): six staged tools —
RFdiffusion → ProteinMPNN → Rosetta pack/minimize → FastRelax → shape filter →
Boltz predict. Each `task.000NNN is in DONE state` line is one asyncflow task.
After both cycles (r0001, r0002) satisfy all Pareto objectives, IMPRESS stops:

```
impress_a.runtime.executor  stop requested: every spec objective satisfied
impress_a.aucam  campaign mock-small-molecule-binding ended:
    every spec objective satisfied (3 report(s) emitted)
```

### 3. Workflow completion and spend accounting

```
[WORKFLOW-...2eb88b94] COMPLETED wall=0.7s rc=0
[SPEND] wf_done  wf=...2eb88b94
    method=exact  source=wf_reported
    cpu_h=0.0000  gpu_h=0.0000  wall_s=0.7  rc=0
```

`method=exact  source=wf_reported` — AuCaM used the measured figures IMPRESS
reported via `reporter.emit()`. For the mock spec the measured spend is near zero
because no real GPU work ran (the displayed `0.0000` is `4e-6 cpu_h` rounded).

### 4. Controller records the live score

```
[CTRL] impress done  progress=1.000  front_size=1
    best=[complex_plddt=0.931  ligand_iptm=0.902
          shape_complementarity=0.838  total_score=-388.446]
    total=1/20  spent={'cpu_hours': 4e-06, 'gpu_hours': 0.0}
```

`ImpressController.on_complete()` fires here. `progress=1.000` — the full Pareto
front is satisfied. `total=1/20` tracks completions toward `goal_n=20`.

### 5. Budget monitoring and policy cycle

```
[BUDGET] cpu_hours: 0.0000/10.0000 (0.0%)  |  gpu_hours: 0.0000/10.0000 (0.0%)
[POLICY] cycle: active=0 queued=0 decisions=0
    launches=1 terminate=False decide=controller
[SPEND] campaign=...  spent_cpu_h=0.0000 spent_gpu_h=0.0000  budget_used=0.0%
[BANDIT]  budget_rem=100.0%  arms={'impress': 'μ=nan'}
[SCHEDULER] LAUNCH impress id=...fc1a3fec  requester=policy_agent
    spending_limit={'cpu_hours': 4.0, 'gpu_hours': 4.0}
```

`[BUDGET]` is logged by `ImpressController.observe()` each cycle — it shows
per-dimension consumption against the campaign-wide `spending` limits from
`campaign.yaml`. A WARNING fires once when either dimension crosses 80%.

`decide=controller` — `is_goal_reached()` returns `False` (1/20), `terminate=False`
→ `launches=1`. The second run receives the same `spending_limit={4.0, 4.0}`.

### 6. Run 4 — AuCaM scheduler drops before launch (budget_floor)

After three successful runs AuCaM's cost learning kicks in (`min_cost_samples=3`):
the scheduler now sizes from the **learned cost** rather than the starting
`spending_limit`. The mock spec reports near-zero GPU spend, so the learned
`gpu_hours ≈ 0`, and `size()` computes `spending_limit[gpu_hours] = 0 × 1.25 = 0`.
The `budget_floor` check catches this before the workflow starts:

```
[BANDIT]  budget_rem=100.0%  arms={'impress': 'μ=1.000'}
[BANDIT]  → impress  ucb=1.833  c_eff=1.414
[SCHEDULER] DROP impress: spending_limit[gpu_hours]=0 < budget_floor 0.006
```

The scheduler computed `alloc.spending_limit` for run 4 and found that
`gpu_hours=0` — the remaining per-workflow budget rounded to zero. That is below
`budget_floor=0.006` (the cost of one IMPRESS cycle, taken from `offer.cost[d].floor`
at `workflow_config()` time). The request is removed from the queue before any
workflow starts: no IMPRESS process, no tasks, no estimated-cost charge.
`unfit_dropped` increments to 1.

After the drop the queue is empty and nothing can run, so the campaign shuts down:

```
[CM] Campaign impress-mock-small-molecule-binding SUMMARY —
    exit=spending_limit run=3 ok=3 ... unfit_dropped=1
```

### 7. Campaign exits — spending_limit

```
========================================================================
  CAMPAIGN SUMMARY  impress-mock-small-molecule-binding
========================================================================
  exit             : spending_limit
  goal reached     : False
  elapsed          : 6.9s

  workflows run    : 3
    completed      : 3
    cancelled      : 0  (cancel rate 0%)
    failed         : 0
    at its limit   : 0 budget, 0 resources
    unfit dropped  : 1
  controller errors: 0

  spent:
    cpu_hours           : 0.000012
    gpu_hours           : 0.000000

  controller summary:
    impress:
      avg_progress        : 1.0
      best_progress       : 1.0
      n                   : 3
========================================================================
```

The same block is written to a file when `--summary` is given (a directory
gets `impress-…_summary.txt`): under Dragon the IMPRESS path reconfigures
root logging, so these records can be missing from the job log entirely, and
then the file is all that says how the campaign ended. `summary_path` in
`campaign_configs/campaign.yaml` sets it for every run.

`unfit_dropped=1` — the one DROP at the scheduler level. All three completed
workflows scored `progress=1.000`, so `avg_progress=1.000`.

The campaign-wide `spending` (10.0 cpu_h, 0.000012 cpu_h used) was never the
constraint. The DROP was driven by AuCaM's **cost learning**: after 3 successful
runs (`min_cost_samples=3` by default), AuCaM switches from the starting
`spending_limit` to the type's **learned cost** × 1.25. The mock spec reports
near-zero GPU spend (`wf_reported gpu_h=0.0000`), so the learned `gpu_hours ≈ 0`.
On run 4, `size()` computed `spending_limit[gpu_hours] = 0 × 1.25 = 0`, which is
below `budget_floor[gpu_hours] = 0.006` → DROP.

---

## Budget control — three layers

| Layer | Where | Log signal | What it does |
|---|---|---|---|
| **AuCaM scheduler DROP — campaign spending** | `[SCHEDULER] DROP` | `unfit_dropped` ++ | Refuses to launch if declared allocation exceeds remaining campaign `spending`; fires before any instance is created |
| **AuCaM scheduler DROP — budget_floor** | `[SCHEDULER] DROP` | `unfit_dropped` ++ | Refuses to launch if `spending_limit` to be passed is below the workflow's `budget_floor` (minimum viable spend); also fires before any instance is created |
| **AuCaM per-workflow limit** | `spending_limit` on `WorkflowConfig` | `[SPEND] method=estimated` | Passes remaining allowance as the workflow's own limit; charges estimated cost if the workflow completes with no real work |
| **IMPRESS gate 5** | `_narrow_budget()` → executor | `rejected at budget` | Applies AuCaM's limit as IMPRESS's own budget; refuses a graph before any task runs |

Enforcement fires outermost-first. In this run the `budget_floor` DROP fired (layer 2):
after 3 real runs the per-workflow budget remainder fell to 0, below `budget_floor=0.006`,
and the scheduler dropped run 4 before IMPRESS ever started.

---

## Score flow

```
IMPRESS tool (Boltz) → metrics dict
  → CampaignDigest.best["ligand_iptm"] / ["complex_plddt"]
  → CampaignDigest.progress  (fraction of Pareto front satisfied)
  → _ReporterSink.report()   (impress_a.integrations.aucam)
  → reporter.emit(score=progress, metrics={cpu_hours, gpu_hours, best, ...})
  → WorkflowResult.final_score / .final_metrics
  → ImpressController.on_complete()  → [CTRL] log line
  → BanditSchedulingPolicy reward    → μ updates → UCB arm selection
```

The score AuCaM's bandit sees is `progress` — a scalar in [0, 1]. The rich
per-objective bests (`ligand_iptm`, `complex_plddt`, etc.) travel in `metrics` and
are logged by the controller but not used for arm selection.

---

## Configuration reference

### `campaign_configs/campaign.yaml`

```yaml
controller:
  goal_n: 20            # ambitious goal — budget exhausts before this is reached
  budget_warn_fraction: 0.80  # WARNING fires when this fraction of budget is used

budget:
  max_concurrent: 2     # max parallel workflow instances
  capacity:             # total resources the CM allocates across all workflows
    cpus: 8
    gpus: 2
  spending:             # campaign-wide total; campaign stops when this is exhausted
    cpu_hours: 10.0
    gpu_hours: 10.0

workflows:
  impress:
    spending_limit:     # per-workflow hard limit; passed to IMPRESS as its budget
      cpu_hours: 2.0
      gpu_hours: 0.5
    resources:          # grant given to each workflow instance
      cpus: 4
      gpus: 1
    stale_timeout_s: 3600.0  # cancel if no report received in this window
    score_floor: 0.0    # cancel THIS workflow mid-run if progress < this (0 = off)
```

### Key CLI flags

| Flag | Default | Description |
|---|---|---|
| `--spec` | *(required)* | Path to IMPRESS campaign spec YAML |
| `--goal-n` | 4 | Completions before campaign stops |
| `--max-concurrent` | 2 | Max parallel workflow instances |
| `--spending-cpu-hours` | — | Override campaign-wide CPU budget |
| `--spending-gpu-hours` | — | Override campaign-wide GPU budget |
| `--score-floor` | 0.0 | Cancel an impress workflow mid-run if its `progress` drops below this |
| `--engine` | concurrent | `concurrent` (local) or `dragon` (HPC) |
| `--telemetry-dir` | — | Write AuCaM telemetry JSONL here |
| `--verbose` | false | DEBUG-level logging |

---

## IMPRESS spec — what `--spec` points to

The spec is an IMPRESS-A campaign YAML describing the protein design problem.
Ready-made specs live in `$IMPRESS_DIR/agent/campaigns/`:

| Spec | Use |
|---|---|
| `mock-small-molecule-binding.yaml` | Local dev — mock tools, seconds, no GPU |
| `delta-small-molecule-smoke.yaml` | Quick Delta smoke test — real tools, small run |
| `delta-small-molecule.yaml` | Full Delta run — RFdiffusion + ProteinMPNN + Rosetta + Boltz |

Key fields in the spec:

```yaml
objectives:
  - {name: complex_plddt,  direction: maximize, min: 0.75}
  - {name: ligand_iptm,    direction: maximize, min: 0.4}
  - {name: shape_complementarity, direction: maximize, min: 0.55}
  - {name: total_score,    direction: minimize}

budget:
  gpu_hours: 4.0
  cpu_hours: 4.0

stages: [mock_rfd3_design, mock_mpnn_design, mock_packmin,
         mock_fastrelax, mock_filter_shape, mock_boltz_predict]
```

AuCaM narrows `budget` to its own `spending_limit` before each run via
`_narrow_budget()` (line 166 in the log).
