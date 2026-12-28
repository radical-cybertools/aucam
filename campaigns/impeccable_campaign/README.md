# Adaptive IMPECCABLE as an AuCaM campaign

The IMPECCABLE drug-discovery funnel [1], steered by AuCaM. The question it
answers: given the same targets, the same stage rules and the same budget,
does AuCaM find **a lead for more of them** than IMPECCABLE does on its own?

AuCaM is not running the funnel's workflows here — the mini-app already does
that. It is given the campaign's goal, and it spends the budget towards that
goal: which target needs work, which compound is worth the expensive stage,
what to stop paying for, when the campaign is done. What is compared is two
ways of budgeting one funnel: the mini-app's own, which gives each target a
fixed share and cannot move it, against AuCaM's.

**This is IMPECCABLE run adaptively, not agentically.** The mini-app drives
the funnel with an LLM agent per target, each one choosing compounds inside a
fixed 120-unit share it cannot leave. Here there is no model in the loop:
AuCaM steers on the measurements as they arrive, across one shared budget.
The baseline it is measured against is that same fixed share without the
agent, so what the numbers compare is how the budget is divided — never a
model's judgment.

The workload comes from the mini-app in
`workflow-mini-apps/examples/agentic-impeccable` — its funnel, stage rules,
cost table and synthetic evidence, imported from your checkout
(`IMPECCABLE_DIR`) and used unchanged; nothing here edits it. The evidence is
synthetic, so the numbers describe the runtime, not the science.

**Three codebases meet here**, so every name below is attributed on first use:

| | what it is | names it owns |
|---|---|---|
| the mini-app | the IMPECCABLE funnel being run | `impeccable.chem`, `impeccable.workers.run_tool`, the stage names `ml1`/`dock`/`cg`/`fg`, and the chemistry parameters `dg_mean`, `dg_spread`, `sigma_cg`, `sigma_fg`, `theta_lead` |
| AuCaM | the manager around it | `CampaignDecision`, `WorkflowReporter`, `LaunchRequest`, `policy_interval_s` |
| this directory | the glue between them | `ImpeccablePolicy`, `p_admit`, `p_cancel`, `fg_slots`, `ready_keep`, `rate_limit`, `time_scale`, the arm names, and every `*.py` here |

## The workload

The mini-app's own `configs/pilot.yaml`, unchanged: **4 target proteins, each
with a 100,000-compound library and 120 budget units.** The goal is a
confirmed lead for every target — a compound whose S3-FG mean is ≤ −10.0
kcal/mol with a standard error (SE) ≤ 0.25. The SE is what makes a lead
*confirmed*: an estimate can look good early and widen on the next result,
so a compound counts only once the measurement has settled.

**For every target, not four leads in total.** The four are four different
proteins, so a second lead on one already solved does not advance the
programme, while a target left with none is a target the campaign failed. The
code scores it that way — `Goal(metric="targets_with_lead",
threshold=n_targets)` — and so does the mini-app, whose own fixed 120 units
per target buy coverage by construction. The distinction decides the result,
and the campaign is open about which way it cuts: counting lead compounds
wherever they fall, the mini-app wins 48 to 39, because it keeps finding
second and third leads on easy targets with units that cannot go anywhere
else. Counting targets that got a lead, it loses 33 to 39.

**One stage dominates the cost.** Confirming one compound through `fg` costs
about 26 of a target's 120 units, so **a target can afford about four shots
at `fg`, and everything else it does is rounding.** The campaign is decided
by one question: which compound goes to `fg`, on which target.

**Targets are not equally hard, and which is which cannot be known in
advance.** Over the 40 targets the mini-app runs, 30 reach a lead on 80 units
or fewer of their 120, 3 need nearly all of them, and 7 spend the whole 120
and fail (`units_by_target` in `results/split-c4-s*.json`). The targets that
succeed hand back 51 units each on average, and the ones that fail could have
used them — but the split is fixed before anyone knows which is which. That
is the opening the campaign exploits.

## The campaign

**Each stage is one AuCaM workflow type** — what the controller starts,
reports on and may cancel. The four are the whole funnel; AuCaM adds no stage
of its own.

| Type | What it does | Tasks | Cost |
|---|---|---|---|
| `ml1` | screens the library, keeps the best 50 | 1 | 1 unit |
| `dock` | docks the survivors | per compound | 0.05 – 0.2 |
| `cg` | a cheap binding estimate | per set | 0.5 |
| `fg` | the confirming estimate: simulation, then precise sets | per round/set | 4 – 5 |

A workflow reports to the controller after every tool call that comes back:
its estimate and SE for each compound, and its `cpus_in_use`; an `fg`
workflow also sends how many results are in. Between calls it polls for
CANCEL, and it runs at most as many calls at once as the CPUs it was given
(`context["resources"]["cpus"]`).

What AuCaM adds is every decision about where the 480 units go — and since
`fg` is where they go, each one is really about which compound gets an `fg`
run, and for how long.

**The controller decides** (`controller.py`, `--mode steer`):

- **where the units go.** One shared budget of 480 units for the campaign,
  instead of 120 locked to each target.
- **which compound goes to `fg`.** Not the mini-app's fixed threshold, but the
  compound most likely to be confirmed on the evidence so far (`P(lead)`). Each
  target gets at most one `fg` run at a time; a target with none running is
  promoted before one that already has a run; and a new run starts only if the
  budget can still afford a run for every other target still without one.
- **what upstream work to do.** The cheap stages are *pulled*: `ml1`, `dock`
  and `cg` run only while a target has fewer than `ready_keep` compounds ready
  to promote, so screening is done to keep `fg` fed rather than for its own
  sake.
- **what to cancel.** An `fg` run whose `P(lead)` has fallen under `p_cancel`
  once its first results are in, and every `fg` run on a target that has just
  got its lead.
- **when to stop.** At a lead for every target.

In the arms below the queue runs in order (AuCaM's `FIFOSchedulingPolicy`).
This directory also ships a policy of its own (`scheduler.py`, `ImpeccablePolicy`,
the `full` arm), which orders the queue by `P(lead)` and gives each `fg` run
a single CPU so its results arrive one at a time. It is measured and not
shown: it ties the arm below on targets, campaigns and units at every CPU
count and uses more `fg` runs, and its one advantage is wall time, which here
is tasks sleeping a mock duration. Moving units towards a promising target is
the controller's job, and that is where the result comes from.

## The arms

Every arm has the same targets, the same stage rules, the same evidence per
compound and the same 480 units. Only what AuCaM decides differs. Each arm
adds one thing to the one above it, so the difference between two neighbours
is the effect of that one change.

| Arm | What it adds |
|---|---|
| `split` | the mini-app: a coordinator and 120 units per target, no lending |
| `pool` | the same coordinators, sharing one budget of 480 units |
| `flood` | + AuCaM launching: stages side by side, every qualifying compound to `fg` at once |
| `steer` | + one compound at a time per target, still the fixed CG threshold |
| `rank0` | + promotion by `P(lead)` instead of the threshold |

## Results

10 seeds (each a different set of 4 targets), 40 targets in all per row. The
CPU count is the campaign's whole allocation (`capacity` in its own YAML). A
stage asks for up to 4 CPUs (`dock`), 2 (`cg`, `fg`) or 1 (`ml1`), and never
more than the campaign has.

**These numbers are from 18 December 2026, before AuCaM stopped tracking
capacity.** AuCaM then divided the CPUs among the workflows running at once, so
at 2 CPUs almost everything queued. Now it tracks only the budget and leaves
placing tasks to the engine, so in these arms the CPU count limits what one
workflow asks for, not how many run together. A rerun on 28 December
gives the same order at 4 CPUs, and the same counts for `split` and `rank0` at
2, 4 and 8:

| rerun | `split` | `pool` | `flood` | `steer` | `rank0` |
|---|---|---|---|---|---|
| campaigns finished | 3/10 | 7/10 | 0/10 | 8/10 | 9/10 |
| targets with a lead | 31/40 | 36/40 | 20/40 | 38/40 | 39/40 |

The figures and the rest of this section use the 18 December numbers.

Everything below is at 4 CPUs, and nothing in it turns on that. Across 2, 4
and 8 the mini-app finishes 4 or 5 campaigns and misses exactly 7 targets,
AuCaM finishes 8 or 9 and misses 1 or 2 (`summaries/sweep.txt`). Capacity
buys concurrency, not leads.

| arm | campaigns finished | targets with a lead | units spent | false leads |
|---|---|---|---|---|
| `split` | 4/10 | 33/40 | 311 ± 37 | 2 |
| `pool` | 7/10 | 36/40 | 371 ± 93 | 4 |
| `flood` | 0/10 | 19/40 | 480 ± 0 | 0 |
| `steer` | 8/10 | 37/40 | 308 ± 103 | 2 |
| `rank0` | 9/10 | 39/40 | 304 ± 108 | 2 |

Each seed is one campaign over 4 targets, so a row is 10 campaigns and 40
targets. **Campaigns finished** is the goal: all 4 of that seed's targets
reached a lead. Units are a mean ± SD over the seeds, out of 480.

**False leads** answer the obvious suspicion — that AuCaM wins by declaring
leads that are not real. A few are: the measurement settles low, the hidden
true value is above the line, and no arm can tell. Both arms have 2, so the
result net of them is unchanged: 37 true leads against 31.

**AuCaM finishes 9 campaigns in 10. The mini-app finishes 4.** Same targets,
same units.

The goal is at least one lead per target. AuCaM gets one for 39 of the 40
targets; the mini-app for 33. The other 33 are the easy ones — every arm
lands them — so the result turns entirely on the 7 the mini-app misses, and
AuCaM finds 6 of them.

A campaign counts only when all 4 of its targets have a lead. The mini-app's
7 misses fall in 6 of its 10 campaigns, so it finishes 4. AuCaM misses one
target and finishes 9. The one it misses is never found by any `P(lead)` arm,
at any capacity; `steer`, on the fixed threshold, does find it.

Both spend about the same: 304 units of 480 against 311. The difference is
where the units go. The mini-app spends the full 120 on each target it
fails — 840 units, 27% of its budget, for no lead — because a target's share
cannot be given to another target.

![Campaigns finished, targets missed, leads per unit](figures/01_leads.png)

**Where the expensive stage goes.** An `fg` run ends one of three ways, and
only one counts towards the goal:

| arm | `fg` runs | found a first lead | duplicate lead | found nothing |
|---|---|---|---|---|
| `split` | 96 | 33 | 15 | 48 |
| `pool` | 117 | 36 | 15 | 66 |
| `flood` | 132 | 19 | 20 | 93 |
| `steer` | 81 | 37 | **0** | 44 |
| `rank0` | **74** | **39** | **0** | 35 |

The mini-app spends 96 `fg` runs to find a first lead for 33 targets; AuCaM
spends 74 to find one for 39. The 15 duplicates are the clearest case of a
unit that could not move: the target is solved, the run adds nothing, and the
budget is locked there anyway. `steer` and `rank0` have none, because a target
gets one `fg` run at a time and no more once it has its lead. The
empty runs fall too, 48 to 35, but less sharply — backing a compound that
fails is the cost of searching at all, and no scheduler removes it.

![fg runs by outcome, duplicate leads, units spent](figures/02_units.png)

**AuCaM never loses a target.** A target is the same problem in every arm —
its chemistry comes from the seed and the target's index, never from the arm
(`target_seed(run_seed, t)`) — so the 40 can be compared one at a time rather
than as two averages. Compared that way AuCaM gains 6 and loses **0**: it
never trades one target away to win another. An exact McNemar test gives
p = 0.031, and p = 0.063 at 2 CPUs, where it gains 5. With 10 seeds the arms
differ on too few targets to do better than that, so the evidence is the
strict dominance rather than the p-value.

Three of the arms are worth a sentence. The rest sit inside the noise.

- **Sharing the budget is the single biggest step** (`pool`, 33/40 → 36/40):
  +3 targets, more than any later arm adds, and it takes no cleverness about
  which compound to run — only a manager that can let a hard target spend
  what an easy one did not need.
- **Launching everything at once is the worst arm of all** (`flood`, 19/40 —
  14 targets fewer than the mini-app, and it never finishes a campaign): with
  no per-target limit every qualifying compound goes to `fg`, and the budget
  is exhausted before most targets have had their turn.
- **Steering the spending wins the rest** (`steer` then `rank0`, 37/40 then
  39/40): one `fg` run per target at a time, then promoting the compound most
  likely to be confirmed rather than the first over a threshold.

Two further arms were run and are not shown, because neither changes the
result.

`rank` adds one rule to `rank0`: cancel an `fg` run that can no longer pay
off. It moves no target on any seed. By the time such a run can be judged,
16 of its 26 units are already spent, so stopping it saves too little to
matter.

`full` adds the scheduling policy in `scheduler.py`, which sets the order of
the queue and the CPUs each run gets. It finds the same 39 targets and
finishes the same 9 campaigns on the same units as `rank0`, and needs 79
`fg` runs to do it where `rank0` needs 74. It does finish sooner, but only in
mock time, so the campaign does not claim it. `summarize.py --all` prints
both arms.

**Per unit spent, the same order holds** (the bottom row of the first
figure):

| split | pool | flood | steer | rank0 |
|---|---|---|---|---|
| 1.06 | 0.97 | 0.40 | 1.20 | **1.28** |

AuCaM converts units into leads about a fifth better than the mini-app, and
`flood` is worse than either by a factor of three. Note `pool` at 0.97: one
shared budget buys three extra leads, but it buys them by spending more, and
only the steering arms make the spending pay.

**The budget is what binds, not the CPUs**, so the last figure plots leads
against units spent: every arm is handed the same 480, and whichever curve is
higher has more leads for the same spend. Each step sits at the spend
recorded when that lead was confirmed, so the curve is exact rather than
sampled. The mini-app's goes flat with budget still unspent; AuCaM's keeps
climbing. That gap is what sharing the budget and steering it buy.

![Targets with a lead against units spent](figures/03_leads_per_unit.png)

## Limits

**The baseline is a reimplementation.** The mini-app's coordinator is an LLM
agent, which this campaign deliberately leaves out and which would not be
reproducible across 210 runs anyway. `--mode split` imitates the structure
that agent works inside: fixed threshold, one workflow per target, 120 units
each, no lending, no call to `P(lead)`. So every comparison is against our
model of the mini-app, and anything that model gets wrong would look like an
AuCaM win. What limits the risk is how little is modelled — the chemistry,
the costs and the stage rules are the mini-app's own code, and the policy is
a few rules in `controller.py`.

**Everything here runs on the mini-app's mock, not on real tools.** Its
chemistry, its per-stage noise and its costs are a synthetic model, stage
durations are simulated (tasks sleep `duration × time_scale`), and units are
the mini-app's own accounting rather than measured node-hours. `P(lead)` is
computed from that model's parameters. What a live run would show is for a
live run to say.

The campaign does not read a compound's true binding energy: it sees only
measurements, as a real one would, and the true value is used after the run
to count false leads.

**Timing varies when workflows overlap.** Tasks sleep real time, so machine
load decides which report reaches the controller first. Re-running three
seeds nine days later left the arms in the same order with much the same
lead counts; what moved was spending, on 27 of 63 runs — 26 of them arms
that run workflows at once, against 1 for the two that run one at a time.

**10 seeds resolves the big steps, not the small ones.** The +3 targets from
sharing the budget and `flood`'s 14-target loss are clear at this sample
size. One or two targets between neighbouring arms — `steer`'s 37 and
`rank0`'s 39 — would need more seeds to order with confidence.

## Running it

```bash
export IMPECCABLE_DIR=~/projects/workflow-mini-apps/examples/agentic-impeccable
cd campaigns/impeccable_campaign

python run_campaign.py --mode split --no-pool     # the mini-app
python run_campaign.py --mode steer               # AuCaM

REPEATS=10 CPUS="2 4 8" ./run_experiments.sh      # the sweep, the table, the figures
python summarize.py results
python plot_results.py results --out figures
```

Results land in `results/`, logs in `logs/`, the table in `summaries/`. The
three figures shown above are written to `figures/`, all at one CPU count
(`--cpus`, default 4), each with the CSV of the values it draws. None has a
time axis, for the reason given above.

`campaign_configs/campaign.yaml` holds the knobs: `p_admit`, `fg_slots`,
`ready_keep`, `p_cancel`, the CPU capacity and `time_scale` (tasks sleep their
stage's duration × this instead of burning a kernel).

## Where each piece lives

| File | What it holds | Owns |
|---|---|---|
| `funnel.py` | the workload: targets, stages, what a compound has been measured at, what it costs, `P(lead)` and `posterior()`. No AuCaM in it. | the state every decision reads |
| `controller.py` | **the experiment's two sides.** `--mode split` is the mini-app's policy, `--mode steer` AuCaM's: what to launch, what to cancel, when the goal is met. One file so the arms are read side by side. | launch, cancel, stop |
| `scheduler.py` | `ImpeccablePolicy`, an AuCaM `SchedulingPolicy`: `select()` orders the queue, `size()` sets each run's CPUs. Only the `full` arm uses it. | order, resources |
| `workflows.py` | `make_stage_block(stage, …)` — the block AuCaM launches for one stage, and the reporting and CANCEL polling inside it. | the workflow boundary |
| `config.py` | the dataclasses behind `campaign_configs/*.yaml`, and where the mini-app is imported from (`IMPECCABLE_DIR`). | knobs |
| `run_campaign.py` | one campaign: builds the spec, runs it, writes `results/<arm>-c<cpus>-s<seed>.json`. | one run |
| `run_experiments.sh` | the sweep: every arm × CPU count × seed, then `summarize.py` and `plot_results.py`. | the experiment |
| `summarize.py` | the results tables from `results/*.json`; `HIDDEN` is the set of arms measured but not shown, with the reason beside it. | the numbers |
| `plot_results.py` | the three figures and a CSV beside each. | the figures |

The split that matters: **`funnel.py` knows nothing about AuCaM, and
`controller.py` holds both policies.** Anything the campaign measures is
state in the funnel; anything the campaign decides is a few lines in the
controller, where the baseline's version of the same decision sits next to
it.

[1] Al Saadi et al., *IMPECCABLE: Integrated Modeling Pipeline for COVID Cure
by Assessing Better Leads*, ICPP '21. https://arxiv.org/abs/2010.06574
