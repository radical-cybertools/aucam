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
