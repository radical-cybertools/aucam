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

Three workflow types — `high_yield` (~95% of runs return a design),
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
`dead_end` runs show as failures, ~4 per campaign, and nothing else does).

The controller's polling interval is a reported variable, not a fixed part of
the design: every arm is run at 0.05 s and at 0.2 s, because cancellation
depends on it and scheduling does not.

## The result

![What each capability adds](figures/ladder.png)

15 repeats per arm, designs returned, with the controller polled every 0.05 s.
The arms are unpaired (see *Limits*), so the contrasts are Welch tests:

| | no controller | + cancel |
|---|---|---|
| **even split** | 54.1 ± 6.1 | 63.3 ± 8.3 (+9.2, p = 0.002) |
| **bandit** | 80.4 ± 4.4 | 87.9 ± 9.4 (+7.5, p = 0.01) |

Measured on 1 and 2 January 2027. ± is the standard deviation across repeats.
*p* is the probability that scatter between repeats alone would produce a
difference this large if the capability changed nothing, and **n.s.** marks a
contrast where that probability is above the conventional 1-in-20 line — this
many repeats cannot tell it from zero. *t* is the difference divided by its own
standard error, so a larger *t* goes with a smaller *p*.

**The scheduler is the result**: +26.3 designs over the baseline (t = 13.5,
p < 0.0001), and +24.7 measured independently with cancellation on. It runs
about as many workflows as the baseline — 61.9 against 60.5 — and changes only
which type they are: 37.3 `high_yield` runs instead of 20.4.

**Cancellation adds less, and pays under both launch policies.** An even split
sends a third of its launches to `dead_end` runs that return nothing; the bandit
sends 15%. Cancelling cuts the `dead_end` runs that go to their end and are
billed in full from 20.0 per campaign to 0.5 under the even split, and from 9.4
to 0.5 under the bandit, and reinvests the budget in 43 more launches in either
case. The rule is not free: it also kills 4.9 `high_yield` runs by mistake under
the even split and 11.3 under the bandit. What it saves outweighs that: the
bandit completes 50.5 `high_yield` runs with cancellation on against 37.3
without.

**The two gains add up.** Together they return 33.9 designs more than the
baseline. Whether cancellation is worth more under one launch policy than under
the other cannot be told apart (the difference is -1.7 ± 3.8).

### What cancellation needs in order to work

Polled every 0.2 s instead — the sweep's default — cancellation gains less, and
not measurably under either policy:

| contrast | 0.2 s | 0.05 s |
|---|---|---|
| even split, none → cancel | +3.3 (n.s.) | **+9.2 (p = 0.002)** |
| bandit, → cancel | +1.3 (n.s.) | **+7.5 (p = 0.01)** |
| the scheduler, at each controller setting | +26 to +31 | +25 to +30 |

What changes is how much of the rule's decision gets through before the runs
end. A mock workflow lasts about 0.9 s, so a 0.2 s interval gives the controller
about 4 looks at a run before it ends, and a 0.05 s interval up to 18:

| per campaign, even split | 0.2 s | 0.05 s |
|---|---|---|
| `dead_end` runs cancelled | 25.9 | 34.1 |
| `dead_end` runs that go to their end and are billed | 4.1 | 0.5 |

At 0.2 s about one in seven of the dead ends still runs to its end; at 0.05 s
almost none do. The scheduler's result is the same at both, because a launch
decision does not depend on reaction time.

**How sure is this?** The scheduler's gain is beyond doubt. Cancellation's is
close to the size of the scatter between sweeps: the two arms without a
controller cannot depend on the interval, and still moved by 2.8 and 4.3 designs
from one sweep to the other. Comparing with those arms from both sweeps
together, 30 repeats each, cancellation at 0.05 s gains 7.8 designs under the
even split (p = 0.004) and 5.4 under the bandit (p = 0.06).

**Reaction time matters less on real hardware, not more.** An IMPRESS-A
workflow on a cluster runs for hours against a policy interval of seconds, so
the ratio there is in the thousands rather than single digits — further along
the same direction as 0.05 s. Neither column here is the realistic one; the
pair is reported to show what the capability needs in order to pay.

**A run still carries a high fixed cost**, which is why the effect stays small
at either interval. A run left alone pays about 0.024 gpu_h for its first design
and less than 0.001 for each one after, so spreading the same 1.51 gpu_h over
more runs lowers the yield per run — 1.91 `high_yield` designs per run becomes
1.60 with cancellation on under the even split, and 1.84 becomes 1.55 under the
bandit. Cancellation wins at 0.05 s in spite of that trade, not because of it: what it saves on runs that would have returned nothing outweighs
what it gives up on runs that would have returned a cheap second design.

## Limits

**Everything the mock changes.** All six IMPRESS-A stages run with
`toolkit: mock` and return seeded draws, so a "design" here has no chemical
meaning; what is copied from the specs that run on real hardware is the chain
of stages, its parameters and every acceptance threshold, so what AuCaM *does*
carries over while how many designs come back does not. Three consequences
follow from that. Billing is the declared cost, which counts graph nodes
rather than compute and is blind to `batch_size`. A mock workflow lasts
about 0.9 s, so the controller gets few looks at a run, and by the time it acts
much of the cost is spent: at a 0.2 s interval a cancelled `dead_end` run has
used 59% of what a full one costs. On a cluster, hours per run against seconds
per cycle, it would act far earlier. And the arms cannot share draws, because
`--seed` makes every instance of a type identical and is therefore left unset:
every contrast is a Welch test rather than a paired one, which needs more
repeats to be as sure. The scheduler is untouched by all of this — it decides
before a run starts.

**The effective budget is 1.51, not 2.0.** The per-workflow limit of 0.5
strands ~0.49 gpu_h once too little remains to launch. Identical in every arm,
so comparisons are unaffected.

**Cancellation's value is specific to this workload.** It pays by stopping
runs that would have returned nothing, so what it is worth depends on how many
of those get launched in the first place: a third of the launches under the even
split, 15% under the bandit. A different mix of types, or a third launch policy,
could give another result — only these two were tested, on one workload.

**The finish rule is off by default.** It ends a run at its first design,
giving up the near-free later ones, and no gain was measured: 4.2 designs fewer
under the even split (p = 0.12) and 1.4 more under the bandit (p = 0.70).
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
left alone), `policy_interval_s` 0.05 (must be well under a workflow's ~0.9 s;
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
