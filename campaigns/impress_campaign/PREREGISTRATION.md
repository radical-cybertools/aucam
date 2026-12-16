# Pre-registration: the capability ladder

Written **before** the mock change was calibrated and before the ladder was
re-run, so that what follows can be wrong. Anything in the results that
contradicts this file stays in the README.

## Why the mock is being changed

The mock chain's outcome is a step function of its parameters. Measured with
`calibrate.py` on `mock-quality-borderline`, 4-6 trials per cell:

| difficulty | diffusion_steps | clears |
|---|---|---|
| 0.40 | 50 | 4/4 |
| 0.45 | 50 | 4/4 |
| 0.50 | 50 | 0/5 |
| 0.50 | 60 | 0/6 |
| 0.50 | 70 | 6/6 |

No pair of knobs produces an arm that pays *sometimes*, so three of the four
AuCaM capabilities have no decision to make and cannot be measured at all.

The cause is in `mock_smb_agents.py`: `ss_fraction` carries a noise band of
`r.uniform(-0.03, 0.03)` against a `difficulty` slope of 0.60, so the run-to-run
spread is worth about 0.05 of difficulty. Four bounded objectives must then
clear together, and a conjunction of four near-deterministic tests is a step.

**The justification for widening it is realism, not AuCaM.** Real diffusion
backbones and folding predictions vary far more than +/-3% between seeds; a
surrogate whose every run returns the same answer is the unrealistic case. The
change is additive: `IMPRESS_A_MOCK_SPREAD` scales every noise band about its
midpoint and defaults to 1.0, so every existing IMPRESS campaign and
`tests/test_mock_smb.py` behave exactly as they do today.

## What is predicted

Directions only, and no magnitudes, since magnitudes from a mock are not
measurements -- the base spec says so itself.

| rung | prediction | why |
|---|---|---|
| `none` | the most expensive | IMPRESS cannot know another run already delivered what the campaign asked for |
| `+goal` | a large saving, no quality cost | measured at 2.6x before the mock change |
| `+prune` | a saving against `+goal` | with spread, some runs will not reach the bar and can be cancelled in flight |
| `+steer` | a saving against `+prune` | the types now differ in payoff per gpu-hour, so there is something to learn |
| `+budget` | a saving against `+steer` ONLY where the budget binds | otherwise it can only add noise, as it did at 4.0 gpu-h against 0.66 spent |

## The rules

1. The spread and the borderline arm's knobs are fixed by `calibrate.py` to a
   pass rate near 50%, **before** the ladder is run. The target is the pass
   rate, not any ladder result.
2. The ladder is then run once at that calibration. No knob is changed in
   response to what the ladder shows.
3. Every rung is reported, including those that save nothing. A flat rung is a
   result about that capability, not a calibration failure to be tuned away.
4. The mock's numbers are behaviours, not measurements. Magnitudes require the
   Delta arms.


---

# Revision, 2026-12-15: the ladder rebuilt

Everything above about a borderline arm and a mock too deterministic to
calibrate was reasoning from a misconfiguration of our own.

**`target_front: 99`.** No run can satisfy 99, so every run burned
`max_cycles` whether it was succeeding or not. Every type then cost the same
(0.060), outcomes looked like a step function, and no scheduler had anything to
tell apart. With `target_front: 3` a run that will succeed stops at about 4
cycles and one that will not is stopped by IMPRESS itself.

**`policy_interval_s: 5.0` against 1.4-second workflows.** The controller woke
between runs and never saw one in flight, so `QualityController.decide` had no
live report to read and issued zero FINISH and zero CANCEL. Every number for
`prune`, `steer` and `budget` was measured with AuCaM's per-cycle decisions
switched off.

**`stagnation_limit` is IMPRESS's own pruning.** At its default of 4 a dead-end
run is stopped after 4 stagnant cycles, costing about what a success costs. It
stays at 4 in every arm. Raising it would make dead ends expensive and flatter
AuCaM's prune rung for free.

## The experiment now

Fixed budget, scored on output. Every arm gets the same gpu-hours and the
campaign is asked for as many designs over the bars as it can get. Same input,
compare outputs -- an arm cannot look good by delivering less, which is the
objection that sank the previous framing.

Three types, by what a campaign gets back:

| type | difficulty | behaviour |
|---|---|---|
| `high_yield` | 0.25 | clears its bars and stops, ~4 cycles |
| `marginal` | 0.50 | clears sometimes; the type the scheduler must weigh |
| `dead_end` | 0.75 | never clears; IMPRESS stops each run itself |

## Predictions

The ladder is drawn along one line: **what needs a view across runs.**

| rung | cross-run? | prediction |
|---|---|---|
| `none` | — | prunes its own dead ends competently |
| `+prune` | no -- duplicates `stagnation_limit` | **little or nothing** |
| `+steer` | yes -- no single run knows its type never pays | the real gain |
| `+allocate` | yes | a gain only if the types differ in cost |

`prune` is predicted flat and will be reported flat if it is. A ladder where
every rung wins reads as marketing.

`goal` is withdrawn as a rung: under a fixed budget, stopping early is a loss.
Its earlier 2.6x was an artifact -- `none` ran at `goal_n=20` and `goal` at
`goal_n=8`, which compared asking for 20 designs with asking for 8. Normalised
to cost per design it was 0.0799 against 0.0758, a 5% difference.
