# HPC demo campaign (`demo-campaign`)

The same synthetic campaign as the [demo campaign
guide](../../docs/demo-campaign-guide.md), set up the way a real one runs on
a cluster: configuration in YAML rather than flags, Dragon as the execution
engine, telemetry on, a command-line workflow beside the Python ones, and a
SLURM script that submits it. It is the campaign to copy when writing your
own for HPC, and the one to run first on a new machine to see whether the
stack works end to end.

Its science is deliberately fake — the point is the machinery around it.

## The workflows

| Type | What it is |
|---|---|
| `sim_worker` | A Python block: synthetic simulation, ~65 % convergence, `n_iters` steps. A run whose score falls below `score_floor` is cancelled. |
| `sim_worker_b` | Faster and more reliable (~90 %, a third of the steps), so the bandit has something to learn: it comes to prefer this arm. |
| `cmd_sim_worker` | The same simulation as a **separate program** (`cmd_sim_worker.py`), launched with `launch_cmd` and reporting through `aucam_client` — the path a non-Python code takes (it would call `aucam-report`). |
| `analysis_worker` | Triggered by a successful sim through a `WorkflowDependency`. The campaign ends when `goal_analyses` of these have completed. |

## Run it locally

```bash
cd campaigns/hpc_campaign
python run_campaign.py                      # all defaults: campaign.yaml + global.yaml
python run_campaign.py --policy fifo -v     # queue order, every launch and cycle
```

It leaves `demo-campaign_summary.txt` in the directory it ran in: the same
summary AuCaM logs, in a file (`summary_path` in the campaign YAML, or
`--summary`). On a cluster that file is what a run has left when its log is
gone — under Dragon a workflow that reconfigures root logging takes AuCaM's
records with it.

| Option | What changes |
|---|---|
| `--campaign-config`, `--global-config` | Which YAMLs to read (see below) |
| `--policy bandit\|fifo\|adr\|llm` | The scheduling policy |
| `--engine default\|concurrent\|dragon` | How workflows are executed |
| `--n-iters`, `--analysis-steps`, `--iter-sleep` | The synthetic work's size |
| `--goal-analyses`, `--max-concurrent` | The goal and how many run at once |
| `--checkpoint-dir`, `--telemetry-dir`, `--summary` | Where state, telemetry and the summary go |
| `-v` | Debug logging |

## Configuration

`campaign_configs/` holds the campaign's own settings and the manager's,
separately — a campaign changes often, a machine's set-up rarely:

| File | For |
|---|---|
| `campaign.yaml` | The campaign: goal, score floor, budget, capacity, per-workflow limits, `summary_path` |
| `campaign_hpc.yaml` | The same, sized for a Delta node |
| `campaign_overuse.yaml` | One type overspends: watch AuCaM cancel it at its limit |
| `campaign_overuse_cpus.yaml` | One type uses twice the CPUs it was given: watch AuCaM cancel it for that |
| `global.yaml` | The manager: engine, policy, telemetry, verbosity |
| `global_hpc.yaml` | The same for Dragon / SLURM (`telemetry.dir` comes from the sbatch script, so `SLURM_JOB_ID` can be in the path) |
| `global_redis.yaml` | Redis as the data backend instead of Dragon |

```bash
python run_campaign.py --campaign-config campaign_configs/campaign_overuse.yaml --n-iters 30
```

## On Delta

Once per machine — the virtual environment, radex and Dragon:

```bash
export WORK_DIR=<your_work_dir>
bash delta_env_setup.sh            # VE at $WORK_DIR/ve/demo_aucam
```

`delta_env_setup.sh` installs AuCaM and Dragon into the VE **first**, then
builds radex's C++ core against *that* Dragon and loads the client to prove
the two agree. Order matters: a core built against another Dragon fails at
the first data-backend call with an undefined `dragon::…` symbol, which
reaches the campaign as an `ImportError` from a background task. A Dragon
upgrade in the VE rebuilds the core (a stamp records which one it was built
against); to force a rebuild, remove `$WORK_DIR/radex/build` and
`$WORK_DIR/radex/install`.

Then submit:

```bash
export SBATCH_ACCOUNT=<project>-delta-gpu
cd campaigns/hpc_campaign
mkdir -p logs
sbatch delta_sbatch.sh             # ENGINE=dragon by default; ENGINE=concurrent for CPU
```

The job writes `logs/demo_%j.out` and `logs/demo_%j.err`, and the campaign
also writes `campaign.log` into the telemetry directory. `logs/` must exist
before you submit: SLURM opens the output file before the script runs, and a
missing directory fails the job with nothing written anywhere.

## Figures

`figures/` redraws the pictures in the docs from real runs
(`doc_figures.py`, `run_impact.py`, `gen_impact_fig.py`); see [the capability
demo](../../docs/cm-advantages.md).

## Reading order

`run_campaign.py` (`build_spec` → `run`) → `workflows.py` (what each type
does) → `controller.py` (the decisions) → `scheduler.py` (the policies) →
`config.py` (the YAML mapping).
