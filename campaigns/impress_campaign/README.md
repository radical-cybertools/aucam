# IMPRESS-A campaign

What does AuCaM add to an IMPRESS-A campaign that IMPRESS-A cannot already do
for itself?

[IMPRESS-A](https://github.com/radical-cybertools/IMPRESS) runs one protein
design campaign: it plans a chain, scores designs, keeps a Pareto front, and
stops itself when the front is satisfied or stops improving. AuCaM runs the
campaign around it: which runs to start, which to stop, where the budget goes.

**Three codebases meet here**, so every name below is attributed on first use:

| | what it is | names it owns |
|---|---|---|
| IMPRESS-A | the design campaign being run | `target_front`, `front_satisfying`, `CampaignDigest`, `stagnation_limit`, `difficulty`, `batch_size`, `ss_fraction` |
| AuCaM | the manager around it | `policy_interval_s`, `live_reports`, `budget_floor` |
| this directory | the glue between them | `quality.front_margin`, `quality.satisfying_designs`, the arm names, and the scripts |

Names from this directory are written `module.name`; the other two are named in
the sentence that introduces them.

Two capabilities are tested, each needing a view across runs that no single
IMPRESS-A run has:

- **Smart scheduler** — launch the type that returns most per GPU-hour.
- **Smart controller** — stop a run that is not going to pay off, before it
  spends the rest of its budget finding out.

## What is counted

**Designs that satisfy every bounded objective**, summed over the campaign's
runs.

This is IMPRESS-A's own count, not one of ours: the `front_satisfying` field of
the `CampaignDigest` each run reports, which is the quantity IMPRESS-A's
`target_front` setting counts toward. This directory reads that field through
`quality.satisfying_designs` and adds nothing to it.

It is deliberately neither of the two things it could be mistaken for:

- **Not runs that produced a design.** IMPRESS-A's `target_front` is 3, so one
  run may return several designs. An arm that ends runs early trades
  designs-per-run for runs-per-budget, and counting runs would hide that trade
  instead of measuring it.
- **Not a margin above the bars.** IMPRESS-A's `CampaignDigest.best` takes each
  objective's extremum independently across the front, so it can clear every
  bar while no single design satisfies all of them at once. That composite
  lives on here as `quality.front_margin`, used only to tell whether a run is
  still improving — never as a success test.

**Checked against IMPRESS-A's own records.** For one campaign kept with
`IMPRESS_A_RUN_ROOT`, IMPRESS-A logged 72 / 63 / 24 designs clearing every
objective bar for `high_yield` / `marginal` / `dead_end`, against 40 / 23 / 0
reported here. The first two are lower because only designs on the Pareto
front are counted and the log includes ones that cleared the bars without
reaching it; all 24 `dead_end` designs are marked `qc: "fail"`, below the
structural integrity floor, so none of them reach the front at all.

## The experiment

Three workflow types — `high_yield` (~100% of runs return a design),
`marginal` (~60%), `dead_end` (0%) — differing only in `difficulty`, the one
mock parameter with no counterpart on the real tools.

Six arms, **the same budget in every one**: two scheduling policies × three
controller settings. The controller does two separable things, so they are
switched independently.

| arm | scheduler | cancels | finishes early |
|---|---|---|---|
| `none` | | | |
| `cancel` | | ✓ | |
| `controller` | | ✓ | ✓ |
| `scheduler` | ✓ | | |
| `both_cancel` | ✓ | ✓ | |
| `both` | ✓ | ✓ | ✓ |

`finishes early` is a second controller rule that is **off by default**: it
ends a run at its first design. It is carried here because the arms measure
it, and reported under *Limits*, where its cost is.

The baseline is IMPRESS-A at full capability: `target_front` and
`stagnation_limit` untouched, and it abandons a hopeless target by itself
(`CampaignAborted` after three consecutive all-failed runs — which is why
`dead_end` runs show as failures, ~3.7 per campaign, and nothing else does).

The controller's polling interval is a reported variable, not a fixed part of
the design: every arm is run at 0.05 s and at 0.2 s, because the cancellation
result depends on it and the scheduling result does not.

## The result

![What each capability adds](figures/ladder.png)

15 repeats per arm, designs returned, with the controller polled every 0.05 s.
The arms are unpaired (see *Limits*), so the contrasts are Welch tests:

| | no controller | + cancel |
|---|---|---|
| **even split** | 57.4 ± 5.1 | 62.1 (+4.7, p = 0.03) |
| **bandit** | 77.4 ± 7.9 | 88.7 (+11.3, p = 0.0005) |

± is the standard deviation across repeats. *p* is the probability that
scatter between repeats alone would produce a difference this large if the
capability changed nothing, and **n.s.** marks a contrast where that
probability is above the conventional 1-in-20 line — this many repeats
cannot tell it from zero. *t* is the difference divided by its own standard
error, so a larger *t* goes with a smaller *p*.

**The scheduler is the result**: +20.0 designs over the baseline (t = 8.2,
p < 0.0001), and +26.7 measured independently with cancellation on. It runs
about as many workflows as the baseline — 61.2 against 61.1 — and changes only
which type they are: 36.1 `high_yield` runs instead of 20.6.

**Cancellation pays under both launch policies.** An even split sends a third
of its launches to `dead_end` runs that return nothing; the bandit sends 17%.
Cancelling cuts the `dead_end` runs that complete and are billed from 20.1 per
campaign to 0.2 under the even split, and from 9.5 to 0.3 under the bandit,
and reinvests the budget in some 40 more launches in either case. The design
count rises 57.4 → 62.1 and 77.4 → 88.7. The rule is not free: it also kills
5.6 `high_yield` runs by mistake under the even split and 8.7 under the
bandit. What it saves outweighs that under both policies, and by more under
the bandit, which completes 50.3 `high_yield` runs with cancellation on
against 36.1 without. **The scheduler and the controller act on different
waste**, and the two barely interact (+6.7 ± 3.5).

### What cancellation needs in order to work

Polled every 0.2 s instead — the shipped default — cancellation still pays,
but less, and under the even split not measurably at all:

| contrast | 0.2 s | 0.05 s |
|---|---|---|
| even split, none → cancel | +1.1 (n.s.) | **+4.7 (p = 0.03)** |
| bandit, → cancel | +9.5 (p = 0.002) | **+11.3 (p = 0.0005)** |
| the scheduler, at each controller setting | +24 to +32 | +20 to +27 |

The rule computes its limit correctly at both settings; what changes is how
much of it gets through before the runs end. A mock workflow lasts 0.77 s, so
a 0.2 s interval gives the controller about 4 looks at a run before it ends and
a 0.05 s interval about 15:

| per campaign, even split | 0.2 s | 0.05 s |
|---|---|---|
| `dead_end` runs cancelled | 24.3 | 34.1 |
| `dead_end` runs that complete and are billed | 6.3 | 0.2 |

At 0.2 s a sixth of the dead ends still finish and are billed; at 0.05 s almost
none do. Under the even split, where a third of the launches are dead ends,
that difference is the whole gap between a measurable gain and none. Under the
bandit, which sends a sixth of its launches there, cancellation pays at either
interval. The scheduler's result is the same at both, because a launch decision
does not depend on reaction time.

**Reaction time matters less on real hardware, not more.** An IMPRESS-A
workflow on a cluster runs for hours against a policy interval of seconds, so
the ratio there is in the thousands rather than single digits — further along
the same direction as 0.05 s, where cancellation pays under both policies.
Neither column here is the realistic one; the pair is reported because the
contrast between them measures what the capability needs in order to pay.

**A run still carries a high fixed cost**, which is why the effect stays small
at either interval. Each launch pays about 0.0236 gpu_h for its first design
and about 0.001 for each one after, so spreading the same 1.51 gpu_h over more
runs lowers the yield per run — 1.91 `high_yield` designs per run becomes 1.51
with cancellation on under the even split, and 1.80 becomes 1.55 under the
bandit. Cancellation wins at 0.05 s in spite of that trade, not
because of it: what it saves on runs that would have returned nothing outweighs
what it gives up on runs that would have returned a cheap second design.

## Limits

**Everything the mock changes.** All six IMPRESS-A stages run with
`toolkit: mock` and return seeded draws, so a "design" here has no chemical
meaning; what is copied from the specs that run on real hardware is the chain
of stages, its parameters and every acceptance threshold, so what AuCaM *does*
carries over while how many designs come back does not. Three consequences
follow from that. Billing is the declared cost, which counts graph nodes
rather than compute and is blind to `batch_size`. A mock workflow lasts
0.77 s, so the controller gets about 4 looks at a run at a 0.2 s policy
interval and about 15 at 0.05 s, and by the time it acts the run has spent
some three quarters of its cost — cancelling saves 28% where the rule aims at
75%, whereas on a cluster, hours per run against seconds per cycle, it would
act far earlier than either column here shows. And the arms cannot share
draws, because `--seed` makes every instance of a type identical and is
therefore left unset: every contrast is a Welch test rather than a paired one,
which reports cancellation at p = 0.05 where pairing would say p = 0.02. The
scheduler is untouched by all of this — it decides before a run starts.

**The effective budget is 1.51, not 2.0.** The per-workflow limit of 0.5
strands ~0.49 gpu_h once too little remains to launch. Identical in every arm,
so comparisons are unaffected.

**Cancellation's value is specific to this workload.** It pays by stopping
runs that would have returned nothing, so what it is worth depends on how many
of those get launched in the first place. Under an even split 28% of launches
are `dead_end` and cancelling gains 3.2 designs; under the bandit only 13% are
and the gain disappears. A different mix of types, or a third launch policy,
could land anywhere between — only these two were tested, on one workload.

**The finish rule is off by default.** It ends a run at its first design,
giving up the near-free later ones, and cost 2.1 designs under the even split;
`--finish` and the `controller` and `both` arms turn it on.


## Running it

```bash
python make_specs.py                  # into specs/, from your IMPRESS checkout ($IMPRESS_DIR)
SPECS_DIR=specs REPEATS=15 BUDGET=2.0 POLICY_INTERVAL=0.05 ./run_experiments.sh   # all six arms
python plot_results.py                                        # redraw only
```

`ARMS="cancel both_cancel"` runs a subset; add `KEEP_RESULTS=1` to append to an
existing sweep.
The figures are redrawn only when `results/` holds at least three runs of every arm
they show, so a spot check, or a sweep of some arms, leaves the committed ones alone.
`FIGURES=1` draws anyway, `FIGURES=0` never does.

The results above are at `POLICY_INTERVAL=0.05`; without it the
sweep polls every 0.2 s, which gives the other column of the comparison. The
sweep prints its configuration first — check `mock spread 6` and `policy every
0.05 s`, and that no arm warns `issued ZERO FINISH/CANCEL
decisions`, which means the controller never saw a run in flight.

Running one campaign directly bypasses that banner, and two settings the sweep
supplies must then be passed by hand: `IMPRESS_A_MOCK_SPREAD` (an environment
variable; the mock defaults to 1.0, where `marginal` never yields) and
`--policy-interval-s` (`campaign.yaml` ships 5.0 for Delta). Both now warn when
missing, because either produces a plausible-looking run that is not comparable
with a sweep.

Settings that decide whether this measures anything: `target_front` 3 (finite,
or every type costs the same), `stagnation_limit` 4 (IMPRESS-A's own default,
left alone), `policy_interval_s` 0.05 (must be well under a workflow's ~1.4 s;
`run_campaign.py` warns otherwise), `IMPRESS_A_MOCK_SPREAD` 6 (at 3 `marginal`
always yields, at 10 `dead_end` starts to).

On Delta, set `SBATCH_ACCOUNT` and `sbatch delta_sbatch.sh`; the top of that
script has the steps.

## Files

| | |
|---|---|
| `run_campaign.py` | the arms and the spec AuCaM runs |
| `controller.py`, `quality.py` | cancellation rules and the scoring |
| `scheduler.py` | the allocation policies |
| `make_specs.py`, `calibrate.py` | the three types, and measuring their yield |
| `run_experiments.sh`, `plot_results.py` | the sweep and the figure |
