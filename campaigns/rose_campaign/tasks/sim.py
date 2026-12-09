"""Simulation task: the initial labelled and unlabelled samples.

A stand-in for a real simulation campaign.  The response is a steep tanh
front and only a few points start labelled, so held-out error starts high and
falls as active learning picks what to label next.  Against a smooth response
blind random sampling is already near-optimal, so a localized feature is what
makes *where* you label matter.

**It runs once per learner.**  ROSE calls the simulation task every
iteration, so without the guard in main() each one would discard the points
active learning had chosen and start again from a fresh draw — silently, with
the learner's metric becoming the scatter of a 40-point model.

`active.py` selects *and* labels the points it picks, so the per-iteration
simulation work lives there.  A campaign with an expensive real simulation
would move that call back here.
"""

from __future__ import annotations

# Run as a bare script by ROSE, so make sibling imports work without the
# caller having to set PYTHONPATH.
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import numpy as np
from _common import SIM_OUT, load, parse_args, save
from _common import rng as make_rng

#: Default steepness of the front; each campaign target sets its own.
SHARPNESS = 12.0


def respond(
    x: np.ndarray, noise: float, rng: np.random.Generator, sharpness: float = SHARPNESS
) -> np.ndarray:
    """The 'simulation': a front at the middle of the domain, plus noise.

    The steeper the front, the more of the variation sits in a narrow band,
    and the more a strategy that spends its labels in that band gains over
    one that spreads them evenly.  On a gentle front the reverse holds.
    """
    signal = np.tanh(sharpness * (x.mean(axis=1, keepdims=True) - 0.5))
    return signal + rng.normal(0, noise, (len(x), 1))


def main() -> None:
    args = parse_args(
        n_labeled=(int, 12),
        n_features=(int, 1),
        noise=(float, 0.02),
        pool=(int, 500),
        seed=(int, None),
        sharpness=(float, SHARPNESS),
        warm_start=(str, None),
    )
    existing = _Path(args.workdir) / SIM_OUT
    if existing.exists():
        # Already bootstrapped: leave what active learning has accumulated.
        print(f"simulation: already bootstrapped in {args.workdir}, nothing to do")
        return

    if args.warm_start:
        # Start from another learner's labelled points and remaining pool:
        # simulations already paid for are not run again.
        (x, y), x_unlabeled = load(args.warm_start, SIM_OUT)
        save(args.workdir, SIM_OUT, ((x, y), x_unlabeled))
        print(f"simulation: warm start from {args.warm_start}, {len(x)} labelled")
        return

    rng = make_rng(args.seed, args.workdir)
    x = rng.random((args.n_labeled, args.n_features))
    y = respond(x, args.noise, rng, args.sharpness)
    x_unlabeled = rng.random((args.pool, args.n_features))
    save(args.workdir, SIM_OUT, ((x, y), x_unlabeled))
    print(f"simulation: {args.n_labeled} labelled, pool {args.pool}, {args.n_features} feature(s)")


if __name__ == "__main__":
    main()
