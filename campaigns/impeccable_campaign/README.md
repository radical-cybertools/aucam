# IMPECCABLE AuCaM Campaign

The IMPECCABLE drug-discovery funnel [1] as an AuCaM campaign, **without
agents**. The question it answers: given the same targets, the same stage
rules and the same budget, does AuCaM find **a lead for more of them** than
IMPECCABLE does on its own?

It is built from the mini-app in
`workflow-mini-apps/examples/agentic-impeccable`, which runs the funnel under
two levels of LLM agents. The agents, LLM transports, MCP server, commit log,
replay and validator are gone. The funnel, its rules, its cost table and its
synthetic evidence are kept, imported from your checkout (`IMPECCABLE_DIR`)
and used unchanged. The evidence is synthetic, so the numbers describe the
runtime, not the science.

**Three codebases meet here**, so every name below is attributed on first use:

| | what it is | names it owns |
|---|---|---|
| the mini-app | the IMPECCABLE funnel being run | `impeccable.chem`, `impeccable.workers.run_tool`, the stage names `ml1`/`dock`/`cg`/`fg`, and the chemistry parameters `dg_mean`, `dg_spread`, `sigma_cg`, `sigma_fg`, `theta_lead` |
| AuCaM | the manager around it | `CampaignDecision`, `WorkflowReporter`, `LaunchRequest`, `policy_interval_s` |
| this directory | the glue between them | `ImpeccablePolicy`, `p_admit`, `p_cancel`, `fg_slots`, `ready_keep`, `rate_limit`, `time_scale`, the arm names, and every `*.py` here |

`IMPECCABLE_DIR` points at the mini-app's checkout; nothing here edits it.

## The workload

The mini-app's own `configs/pilot.yaml`, unchanged: **4 target proteins, each
with a 100,000-compound library and 120 budget units.** The goal is a
confirmed lead for every target — a compound whose S3-FG mean is ≤ −10.0
kcal/mol with a standard error ≤ 0.25.

**One stage dominates the cost.** Taking a compound through `fg` is 4
DeepDriveMD rounds at 4 units and at least 2 ESMACS-FG sets at 5, so about 26
of a target's 120 units. A dock is 0.05 and a screen is 1. **A target can
afford about four shots at `fg`, and nothing else it does costs enough to
matter.** So the campaign is decided by one question: which compound goes to
`fg`, on which target.

**Targets are not equally hard.** Of the 40 targets the mini-app runs at 4
CPUs, 30 reach a lead having spent 80 or fewer of their 120 units, 3 reach one
only after spending nearly all of them, and 7 burn all 120 and fail. Which is
which cannot be known before the run.

| Units spent of 120 | T0 | T1 | T2 | T3 |
|---|---|---|---|---|
| seed 1 | 116.3 | 62.3 | 70.8 | **120.0** |
| seed 2 | 66.9 | **120.0** | **120.0** | 60.3 |
| seed 3 | 72.5 | **120.0** | 63.0 | 61.3 |
| seed 4 | 57.8 | 63.6 | 56.2 | 115.2 |
| seed 5 | 67.8 | 72.2 | 63.6 | 62.5 |
| seed 6 | **120.0** | 60.5 | 63.4 | 61.2 |
| seed 7 | 77.0 | 60.9 | **120.0** | 62.0 |
| seed 8 | 59.4 | 71.2 | 61.9 | **120.0** |
| seed 9 | 57.1 | 68.2 | 66.6 | 60.8 |
| seed 10 | 67.7 | 60.8 | 64.0 | 110.6 |

Bold is a target that spent its whole budget without a lead
(`units_by_target` in `results/split-c4-s*.json`). The mini-app gives each
target 120 units of its own, so the bold targets fail while the targets that
succeed hand back a mean of 51 units each. That split has to be chosen before
anyone knows which cell is bold.

## The campaign

**Each stage is an AuCaM workflow type:**

| Type | Launched with | Runs | Tasks (cost, duration) |
|---|---|---|---|
| `ml1` | `{target, batch}` | the surrogate on 2,000 compounds; keeps the top 50 | 1 (1 unit, 0.5 s) |
| `dock` | `{target, compounds}` ≤ 20 | dock each; re-dock the borderline ones | per compound (0.05/0.2, 0.05/0.2 s) |
| `cg` | `{target, compounds}` ≤ 5 | coarse ESMACS sets until SE ≤ 0.35 | per set (0.5, 0.5 s) |
| `fg` | `{target, compounds}` | DeepDriveMD rounds until pose shift ≤ 0.1, then fine ESMACS sets until SE ≤ 0.25 | per round/set (4 and 5, 4 s and 5 s) |

Every stage call is one task on AuCaM's engine, running the mini-app's
`impeccable.workers.run_tool` unchanged. A workflow runs at most as many tasks
at once as the CPUs it was given (`context["resources"]["cpus"]`).

**Each workflow reports to the controller** after every task that comes back:
the stage's per-compound estimates and SEs, and its `cpus_in_use`. An `fg`
workflow also sends its running S3-FG mean, SE and set count. Between tasks it
polls for CANCEL.

**The controller decides** (`controller.py`, `--mode steer`):

- **where the units go.** One pool of 4 × 120 units for the campaign, instead
  of 120 locked to each target.
- **which compound goes to `fg`.** Not the mini-app's fixed CG threshold, but
  the compound with the best `P(lead)` — the chance it is confirmed, from the
  library prior and its ML1, docking and S3-CG measurements, with the pose
  bias an S3-FG set still carries. A target runs **one at a time**: a second
  compound is worth starting only once the first has failed. Targets with
  nothing running are served first, and a run is funded only while the pool
  still holds one shot for every other target that has none.
- **what upstream work to do.** Screening, docking and `cg` are *pulled*: they
  run only while a target has fewer than `ready_keep` compounds worth
  promoting. A screen is worth nothing except as a candidate for the stage
  that costs.
- **what to cancel.** An `fg` run whose `P(lead)` is under `p_cancel` once its
  first sets are in, and every `fg` run on a target that has just got its lead.
- **when to stop.** At a lead for every target.

**The scheduler decides** (`scheduler.py`, `ImpeccablePolicy`): closest to a
lead first, and one CPU per `fg` run so its sets come back one at a time and
the controller can cancel on the first rather than pay for a second.

## The arms

Every arm has the same targets, the same stage rules, the same evidence per
compound and the same 480 units. Only what AuCaM decides differs.

| Arm | What it adds |
|---|---|
| `split` | the mini-app: a coordinator and 120 units per target, no lending |
| `pool` | the same coordinators, sharing one pool of 480 units |
| `flood` | + AuCaM launching: stages side by side, every qualifying compound to `fg` at once |
| `steer` | + one compound at a time per target, still the fixed CG threshold |
| `rank0` | + promotion by `P(lead)` instead of the threshold |
| `rank` | + cancelling an `fg` run that cannot pay off |
| `full` | + the AuCaM scheduler |

## Results

10 seeds (each a different set of 4 targets), 40 targets in all per row, at 4
CPUs. The full sweep at 2, 4 and 8 CPUs is in `summaries/sweep.txt`.

```
arm    cpus  n     leads   runs           units        time s           fg         cut false
split     4 10  33/40     4/10     310.6 ± 37.3     5.6 ± 0.7    9.6 ± 1.2   0.0 ± 0.0     2
pool      4 10  36/40     7/10     371.4 ± 92.8     6.8 ± 2.3   11.7 ± 2.8   0.0 ± 0.0     4
flood     4 10  19/40     0/10      480.0 ± 0.0             -   13.2 ± 0.6   0.0 ± 0.0     0
steer     4 10  37/40     8/10    308.4 ± 103.3     8.5 ± 2.5    8.1 ± 3.6   0.0 ± 0.0     2
rank0     4 10  39/40     9/10    304.1 ± 108.4     8.5 ± 2.8    7.4 ± 3.5   0.0 ± 0.0     2
rank      4 10  39/40     9/10    306.0 ± 112.1     8.6 ± 3.1    7.5 ± 3.6   0.3 ± 0.7     2
full      4 10  39/40     9/10    302.6 ± 122.4     6.8 ± 3.0    7.9 ± 3.6   0.6 ± 0.8     3
```

`leads`: targets that reached a lead. `runs`: seeds where every target did.
`time`: to the last target's first lead, over the seeds that finished.
`fg`: compounds taken into `fg`. `cut`: `fg` runs cancelled.

**AuCaM finds leads for 39 of 40 targets and finishes 9 campaigns in 10,
against 33 of 40 and 4 in 10 for the mini-app, on the same units.** Both spend
about the same in total (306 of 480 against 311), but they spend it
differently: the mini-app's units go on targets it then abandons, AuCaM's go
on finishing them, and it takes about two compounds fewer into `fg` doing it.
On the seeds the mini-app also finishes, AuCaM uses about a fifth fewer units
(below). These are the 4-CPU figures: at 2 and 8 CPUs the mini-app finishes 5
campaigns in 10 rather than 4, so the gap in finished campaigns is 4 rather
than 5. One target — seed 7's third — is the single lead the `P(lead)` arms
never find, at any CPU count, though `steer` finds it on the fixed
threshold.

**Where the gain comes from**, in leads per step at 4 CPUs:

| Step | Leads | Finished runs |
|---|---|---|
| `split` — the mini-app | 33/40 | 4/10 |
| `pool` — one shared budget | 36/40 (+3) | 7/10 |
| `steer` — one compound at a time | 37/40 (+1) | 8/10 |
| `rank0` — promotion by `P(lead)` | 39/40 (+2) | 9/10 |
| `rank` — + cancelling | 39/40 (+0) | 9/10 |
| `full` — + the scheduler | 39/40 (+0) | 9/10 |

- **Sharing one budget across the targets is the biggest single step** (+3
  leads, +3 finished campaigns, the same at 2, 4 and 8 CPUs). It needs no
  cleverness about which compound to run — only a manager that can see all
  four targets at once and let a hard one spend what an easy one did not need.
- **Launching everything at once is far worse than the mini-app** (`flood`,
  19/40, never finishes). With no per-target cap, every compound past the CG
  threshold goes to `fg` and drains the shared pool. Concurrency is not the
  win here; against a fixed budget it is the risk.
- **Searching one compound at a time** recovers that and adds a little
  (`steer`, +1).
- **Promoting by `P(lead)` adds about as much again as the search** (`rank0`,
  +2 at 4 and 8 CPUs, +0 at 2). It ranks candidates across all four targets
  with one number and will promote a compound the fixed −9.0 threshold
  rejects, when that is a target's best remaining chance.
- **Cancelling changes nothing measurable** (`rank`): the same leads on every
  seed at every CPU count, units within noise, 0.3 runs cancelled per
  campaign. By the time an S3-FG set can be judged, the compound's four
  DeepDriveMD rounds — 16 of its 26 units — are already spent. The rule is in
  the controller because it is correct, not because it pays here.
- **The scheduler buys time, not leads** (`full`): the same 39/40 at 4 CPUs,
  and it is the only AuCaM arm that is not slower than the mini-app (below).
  At 8 CPUs it costs one — 38/40 and 8 finished runs against `rank`'s 39 and
  9 — which is inside the run-to-run noise described under *Limits*.

**AuCaM is slower in wall time.** Paired on the seeds the mini-app finished
(`summarize.py`'s second table), it uses about a fifth fewer units and takes
about a sixth longer:

```
arm    cpus  n        time s  vs base           units  vs base
split     4  4     5.6 ± 0.7    1.00x    278.7 ± 23.3    1.00x
steer     4  4     6.5 ± 1.7    1.18x    226.8 ± 51.1    0.81x
rank      4  4     6.4 ± 2.0    1.16x    226.6 ± 58.8    0.81x
full      4  4     4.4 ± 2.0    0.80x    199.2 ± 65.3    0.71x
```

That is the trade the search makes: one `fg` compound at a time per target
costs wall-clock time and saves units, and `fg_slots` in the config is the
knob. Turning the scheduler on pays the time back at 2 and 4 CPUs (0.88x and
0.80x) but not at 8, where nothing is waiting for a CPU.

**This campaign is bound by units, not CPUs.** Figure 4 shows the mini-app
keeping 70% of the CPUs allocated and reaching 2 of 4 targets, while AuCaM
reaches 4 of 4 using 35%. Busy CPUs are not the goal.

**On false leads** (a confirmed lead whose hidden true dG is above the line):
0 to 4 per 40 targets, with no consistent difference between the arms.
Promoting by `P(lead)` picks better compounds to try; it does not make the
confirmation test stricter.

## Limits

**The baseline is a reimplementation.** `--mode split` is this controller
emulating the mini-app's coordinator: the mini-app's chemistry
(`impeccable.chem`), its fixed CG threshold, one workflow per target and 120
units each, with no call to `P(lead)`. It reproduces the mini-app's policy,
not its code.

**`P(lead)` knows the mock's parameters.** Its posterior is built from the
mini-app's own `dg_mean`, `dg_spread`, `sigma_cg`, `sigma_fg` and pose bias,
which a real campaign would have to estimate, so promotion is better
calibrated here than it would be on real tools. It never reads a compound's
hidden true dG — that is used only to count false leads afterwards.

**The outcome is not deterministic in the CPU count.** Concurrency changes
which compounds are in flight when the budget runs out. The mini-app finds the
same 33 of 40 leads at 2, 4 and 8 CPUs but finishes 4 campaigns at 4 and 5 at
the other two, so a one-lead difference between adjacent rungs is inside this
noise. Only the pooling step (+3) and `flood`'s collapse (−14) sit well
outside it.

**Times are mock durations.** Wall-clock figures come from tasks sleeping
their stage's duration × `time_scale`, and units are the mini-app's own cost
model, not measured node-hours. The ordering of the arms should survive on
real tools; the ratios should not be read as speedups.

**10 seeds, 40 targets per row.** Enough to separate the pooling step and
`flood`, not enough to separate `rank0`, `rank` and `full` from each other.

## Running it

```bash
export IMPECCABLE_DIR=~/projects/workflow-mini-apps/examples/agentic-impeccable
cd campaigns/impeccable_campaign

python run_campaign.py --mode split --no-pool     # the mini-app
python run_campaign.py --mode steer               # AuCaM

REPEATS=5 CPUS="2 4 8" ./run_experiments.sh       # the sweep, the table, the figures
python summarize.py results
python plot_results.py results --out figures
```

Results land in `results/`, logs in `logs/`, the table in `summaries/`, the
figures in `figures/`:

| Figure | Shows |
|---|---|
| `01_leads.png` | targets that reached a lead, per arm and CPU count |
| `02_units.png` | units spent, against the units available |
| `03_leads_over_time.png` | targets with a lead against time |
| `04_cpu_use.png` | CPUs allocated over time by stage, the mini-app vs AuCaM |

`campaign_configs/campaign.yaml` holds the knobs: `p_admit`, `fg_slots`,
`ready_keep`, `p_cancel`, the CPU capacity and `time_scale` (tasks sleep their
stage's duration × this instead of burning a kernel).

`_to_delete/` holds the earlier single-target planner; it is not used.

[1] Al Saadi et al., *IMPECCABLE: Integrated Modeling PipelinE for COVID Cure
by Assessing Better LEads*, ICPP '21. https://arxiv.org/abs/2010.06574
