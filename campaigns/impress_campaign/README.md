# IMPRESS-A campaign

What does AuCaM add to an IMPRESS-A campaign that IMPRESS-A cannot already do
for itself?

[IMPRESS-A](https://github.com/radical-cybertools/IMPRESS) runs one protein
design campaign: it plans a chain, scores the designs, keeps a Pareto front,
and stops itself when the front is satisfied or stops improving. AuCaM runs the
campaign -- which runs to start, which to stop, and where the
budget goes.

## The two capabilities

**Smart controller -- adaptive cancellation.** Stop a run that will not pay for
itself: its quality has gone flat, or it has spent more than a design costs the
campaign's cheapest-performing type.

**Smart scheduler -- adaptive allocation.** Launch the type that returns most
per GPU-hour, so budget follows what pays.

Both need something no single IMPRESS-A run has: **a view across runs.**
IMPRESS stops a run whose own front has stalled, but nothing in one run says
that its whole *type* never pays, or that another type pays twice as often.

## The experiment

Three workflow types, differing in how often they yield a design that clears
every declared threshold:

| type | yields |
|---|---|
| `high_yield` | ~100% |
| `marginal` | ~60% -- the type the scheduler has to weigh |
| `dead_end` | 0% |

Four arms, **the same GPU-hour budget in every one**, scored on how many good
designs come back. The baseline is IMPRESS-A at full capability: its own
`target_front` and `stagnation_limit` untouched, so it cancels its own dead
ends. Anything AuCaM saves is saved on top of that.

| arm | controller | scheduler |
|---|---|---|
| `none` | | |
| `controller` | ✓ | |
| `scheduler` | | ✓ |
| `both` | ✓ | ✓ |

## The result

![What each capability adds](figures/ladder.png)

15 repeats, 2.0 GPU-hours per arm:

| arm | good designs returned | more than IMPRESS-A alone |
|---|---|---|
| IMPRESS-A alone | 31.9 ± 2.0 | — |
| + smart controller | 34.3 ± 3.5 | **+2.3 designs** |
| + smart scheduler | 45.4 ± 2.6 | **+13.5 designs** |
| **both** | **56.6 ± 3.5** | **+24.7 designs** |

So the scheduler returns 45.4 designs where IMPRESS-A alone returns 31.9:
13.5 more, for the same GPU-hours.

Each arm ran 15 times; the ± is how much those runs varied. Both gains are
bigger than that variation, so neither is chance. The scheduler's gain is 16
times its own uncertainty, which puts it beyond doubt. The controller's is 2.3
times — just past the usual threshold of 2, so real but small.

Best design quality is 0.78–0.82 in every arm, so nothing here is bought by
lowering the bar.

**The two capabilities amplify each other.** Each is worth something on its
own: the controller +2.3 designs, the scheduler +13.5. If those simply added
up, `both` would return 31.9 + 2.3 + 13.5 = **47.7**. It returns **56.6** —
nearly nine designs more than the sum of its parts. That gap is six times its
own uncertainty, so it is not an artefact of the repeats.

Read it from the controller's side and it is starker. Adaptive cancellation is
worth **+2.3** designs alone (34.3 − 31.9), and **+11.2** when the scheduler is
there too (56.6 − 45.4) — **about five times more valuable in combination than
by itself.**

The middle panel of the figure is why. The controller frees budget, but on its
own it hands that budget back to the same even split — a third of it returns to
`dead_end`. Only the scheduler decides where a freed GPU-hour goes. **Freeing
budget pays only if something knows where to spend it.**

## The setup

Numbers that decide whether this measures anything:

| | | why |
|---|---|---|
| `target_front` | 3 | finite. At 99 nothing can satisfy it, every run burns `max_cycles`, every type costs the same, and no scheduler has anything to tell apart |
| `stagnation_limit` | 4 | **IMPRESS's own default, left alone.** It is the framework's own pruning; raising it would make dead ends expensive and flatter AuCaM for free |
| `policy_interval_s` | 0.2 | must be well under a workflow's duration (~1.4 s here). At the shipped 5.0 the controller never sees a run in flight and cannot cancel anything |
| `IMPRESS_A_MOCK_SPREAD` | 6 | run-to-run spread. At 3 `marginal` always yields; at 10 `dead_end` starts yielding and the types stop meaning what they are named |

The controller's thresholds are fractions of the *measured* cost of a design,
not constants — the same argument it makes against a fixed `stagnation_limit`.

## Running it

```bash
python make_specs.py --from $IMPRESS_DIR/campaigns/mock-small-molecule-binding.yaml --out specs
SPECS_DIR=specs REPEATS=15 BUDGET=2.0 ./run_experiments.sh
python plot_results.py      # redraw without re-running
```

The sweep prints its configuration first; check it before trusting the numbers.
One arm alone: `python run_campaign.py --multi-arm --ladder none`.

On Delta, set `--account` in `delta_sbatch.sh` and `sbatch` it;
`delta_env_setup.sh` reports any missing dependency.

## What this does and does not show

**These are behaviours, not measurements.** The six tools are `toolkit: mock`
surrogates whose metrics are seeded draws, and the base spec says so itself:
*"a campaign behaviour observed here is the behaviour the real campaign would
show; a number observed here is not a measurement."* The direction and the
mechanism transfer; the magnitudes need the Delta arms.

The three types are **constructed** — `difficulty` is the one mock parameter
with no counterpart on the real tools — so that a scheduler has something to
learn. The yields above are what that construction produces, measured.

`+2.3` for the controller alone is the least robust number here: its variance
is nearly double the baseline's.

## Files

| | |
|---|---|
| `run_campaign.py` | the arms, and the spec AuCaM runs |
| `controller.py`, `quality.py` | the capabilities: cancellation rules and the campaign goal |
| `scheduler.py` | the allocation policies |
| `make_specs.py` | writes the three arms from IMPRESS's own mock spec |
| `calibrate.py` | measures how often an arm yields, for setting the three types |
| `run_experiments.sh`, `plot_results.py` | the sweep and the figure |
| `PREREGISTRATION.md` | what was predicted, before the numbers existed |
