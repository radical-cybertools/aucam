"""Simulation task: produce labelled and unlabelled samples.

A stand-in for a real simulation campaign.  The response is a sharp
transition — a steep tanh front at the middle of the domain — and only a few
points are labelled to begin with, so held-out error starts high and falls as
active learning picks what to label next.

The shape is chosen deliberately.  Against a smooth response and a uniform
pool, blind random sampling is already near-optimal coverage and no active
learning strategy can beat it; the campaign would then be measuring nothing.
A localized feature is what makes *where* you label matter, which is the
premise of active learning and the thing AuCaM is steering.

--n_labeled and --n_features let an adaptive schedule grow the problem
between iterations.
"""

from __future__ import annotations

# Run as a bare script by ROSE, so make sibling imports work without the
# caller having to set PYTHONPATH.
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import numpy as np
from _common import SIM_OUT, parse_args, save

#: Steepness of the front; higher concentrates the interesting region further.
SHARPNESS = 12.0


def respond(x: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
    """The 'simulation': a steep front at the middle of the domain, plus noise.

    Flat either side and almost all of the variation in a narrow band, so a
    strategy that spends its labels in that band learns the response with far
    fewer simulations than one that spreads them evenly.
    """
    signal = np.tanh(SHARPNESS * (x.mean(axis=1, keepdims=True) - 0.5))
    return signal + rng.normal(0, noise, (len(x), 1))


def main() -> None:
    args = parse_args(
        n_labeled=(int, 12), n_features=(int, 1), noise=(float, 0.02), pool=(int, 500)
    )
    rng = np.random.default_rng()
    x = rng.random((args.n_labeled, args.n_features))
    y = respond(x, args.noise, rng)
    x_unlabeled = rng.random((args.pool, args.n_features))
    save(args.workdir, SIM_OUT, ((x, y), x_unlabeled))
    print(f"simulation: {args.n_labeled} labelled, pool {args.pool}, {args.n_features} feature(s)")


if __name__ == "__main__":
    main()
