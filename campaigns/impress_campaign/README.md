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
| **even split** | 56.9 ± 3.6 | 60.1 (+3.2, p = 0.05) |
| **bandit** | 84.9 ± 8.4 | 82.7 (−2.2, n.s.) |

± is the standard deviation across repeats. *p* is the probability that
scatter between repeats alone would produce a difference this large if the
capability changed nothing, and **n.s.** marks a contrast where that
probability is above the conventional 1-in-20 line — this many repeats
cannot tell it from zero. *t* is the difference divided by its own standard
error, so a larger *t* goes with a smaller *p*.

**The scheduler is the result**: +28.0 designs over the baseline (t = 11.9,
p < 0.0001), and +22.6 measured independently with cancellation on. It runs
about as many workflows as the baseline — 59.1 against 57.6 — and changes only
which type they are: 36.5 `high_yield` runs instead of 20.9.

**Cancellation pays only where the launch policy wastes budget.** Under an even
split, 28% of launches are `dead_end` runs that return nothing. Cancelling cuts
those from 16.1 completed per campaign to 0.9 and reinvests the budget in 26
more launches. The design count rises 56.9 → 60.1, which at p = 0.05 is only
suggestive; the mechanism behind it, below, is not ambiguous at all. Under the
bandit only 13% of launches are `dead_end`, so there is far less to recover,
and the 4.9 `high_yield` runs the rule kills by mistake erase the gain (−2.2,
n.s.). **The scheduler prevents the waste the controller can only
interrupt** — which is why the two barely interact (+5.4 ± 3.1).

### What cancellation needs in order to work

Polled every 0.2 s instead — the shipped default — the same sweep makes
cancellation look harmful:

| contrast | 0.2 s | 0.05 s |
|---|---|---|
| even split, none → cancel | −1.7 | **+3.2** |
| bandit, → cancel | −0.6 | −2.2 |
| the scheduler, at each controller setting | +23 to +29 | +23 to +29 |

The rule computes its limit correctly at both settings; what changes is whether
it can act in time. A mock workflow lasts 0.77 s, so a 0.2 s interval gives the
controller about 4 looks at a run before it ends and a 0.05 s interval about
15. The difference shows up directly in how much the rule gets through:

| per campaign, even split | 0.2 s | 0.05 s |
|---|---|---|
| controller decisions | 24 | 74 |
| `dead_end` runs cancelled | 5.7 | 26.7 |
| `dead_end` runs that complete and are billed | 14.0 | 0.9 |

That is the whole effect: at 0.2 s most dead ends finish before the controller
reaches them. The scheduler's result is the same at both intervals, because a
launch decision does not depend on reaction time.

**This is a mock-timescale artefact and it inverts on real hardware.** An
IMPRESS-A workflow on a cluster runs for hours against a policy interval of
seconds, so the ratio there is in the thousands rather than single digits.
Neither column is the realistic one; the pair is reported because the contrast
between them is this campaign's clearest measurement of what the capability
needs in order to pay.

**A run still carries a high fixed cost**, which is why the effect stays small
at either interval. Each launch pays about 0.0236 gpu_h for its first design
and about 0.001 for each one after, so spreading the same 1.51 gpu_h over more
runs lowers the yield per run — 1.92 `high_yield` designs per run becomes 1.65
with cancellation on. Cancellation wins at 0.05 s in spite of that trade, not
because of it: what it saves on runs that would have returned nothing outweighs
what it gives up on runs that would have returned a cheap second design.

## Limits

**The chemistry is simulated; the campaign around it is not.** All six
IMPRESS-A stages run with `toolkit: mock`: they return numbers drawn from a
generator seeded on their inputs, so a "design" here has no chemical meaning.
The chain of stages, its parameters and every acceptance threshold are copied
from the specs that run on real hardware. So what AuCaM does — which runs it
starts, which it stops, where the budget goes — is what it would do on the
real campaign; how many designs come back is not.

**"GPU-hours" means cycles executed.** AuCaM is billed the *declared* cost and
the estimator reads no parameters, so the budget counts graph nodes, not
compute, and is blind to `batch_size`. This is not what makes a run's extra
designs nearly free: those arrive in the *same* cycles from the same batch of
8, so a run returning 3 designs costs 1.08x one returning 1. Charging per
candidate instead would leave that ratio intact.

**The effective budget is 1.51, not 2.0.** The per-workflow limit is 0.5, so
once less than that remains nothing can launch and ~0.49 gpu_h is stranded.
Identical in every arm (spread 0.4%), so comparisons are unaffected.

**Neither polling interval resembles real hardware.** At 0.2 s a cancelled run
has already spent 0.017 gpu_h against the ~0.006 the rule aims at — 28% of a
run's cost saved where the policy intends 75%. On a cluster a run takes hours
and a policy cycle seconds, so a cancel would land with margin neither column
gives it. The scheduler is unaffected: it decides before a run starts.

**The controller's verdict is workload-shaped.** What cancellation recovers is
bounded by how much of a run is unspent when it becomes identifiably hopeless,
and by how much hopeless work the launch policy admits at all. Two points on
that space are tested, not the space.

**The arms are unpaired.** `--seed` is deliberately unset, so repeats differ
but arm *i* and arm *j* do not face the same draws: every contrast is a Welch
test. Pairing by repeat index would report the cancellation result as t = 2.5
(p = 0.02) rather than t = 2.0 (p = 0.05); that pairing is not justified, so
the weaker figure is the one quoted. The scheduler's contrast is t = 11.9
either way.

**Two capabilities are off by default.** The finish rule (`finish_on_deliver`,
turned on by `--finish` and by the `controller` and `both` arms) ends a run at
its first design, forfeiting the near-free later ones: it costs 2.1 designs
under the even split, cost 3.3 at 0.2 s, and its +4.5 with the scheduler is
noise. Cost learning (`learn`) is off in every arm, so AuCaM's allocation
sizing is not exercised here.

**The metric is verified against IMPRESS-A's own records.** For one campaign
kept with `IMPRESS_A_RUN_ROOT`, its `results.jsonl` holds 72 / 63 / 24 designs
clearing every bar for the three types, against 40 / 23 / 0 reported: front
membership makes the reported figure a subset, and all 24 `dead_end` designs
carry `qc: "fail"`, below the integrity floor, so they never reach the front.

## Running it

```bash
python make_specs.py --from $IMPRESS_DIR/campaigns/mock-small-molecule-binding.yaml --out specs
SPECS_DIR=specs REPEATS=15 BUDGET=2.0 ./run_experiments.sh   # all six arms
python plot_results.py                                        # redraw only
```

`ARMS="cancel both_cancel"` runs a subset; add `KEEP_RESULTS=1` to append to an
existing sweep. The sweep prints its configuration first — check `mock spread
6` and `policy every 0.2 s`, and that no arm warns `issued ZERO FINISH/CANCEL
decisions`, which means the controller never saw a run in flight.

Running one campaign directly bypasses that banner, and two settings the sweep
supplies must then be passed by hand: `IMPRESS_A_MOCK_SPREAD` (an environment
variable; the mock defaults to 1.0, where `marginal` never yields) and
`--policy-interval-s` (`campaign.yaml` ships 5.0 for Delta). Both now warn when
missing, because either produces a plausible-looking run that is not comparable
with a sweep.

Settings that decide whether this measures anything: `target_front` 3 (finite,
or every type costs the same), `stagnation_limit` 4 (IMPRESS-A's own default,
left alone), `policy_interval_s` 0.2 (must be well under a workflow's ~1.4 s;
`run_campaign.py` warns otherwise), `IMPRESS_A_MOCK_SPREAD` 6 (at 3 `marginal`
always yields, at 10 `dead_end` starts to).

On Delta, set `--account` in `delta_sbatch.sh` and `sbatch` it.

## Files

| | |
|---|---|
| `run_campaign.py` | the arms and the spec AuCaM runs |
| `controller.py`, `quality.py` | cancellation rules and the scoring |
| `scheduler.py` | the allocation policies |
| `make_specs.py`, `calibrate.py` | the three types, and measuring their yield |
| `run_experiments.sh`, `plot_results.py` | the sweep and the figure |
