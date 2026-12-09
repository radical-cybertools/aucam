"""Active-learning task: label the most informative samples and refit.

--strategy is what the AlgorithmSelector learner races:

* ``coverage`` — take the pool points furthest from anything already
  labelled, filling in the parts of the domain the surrogate has not seen.
* ``uncertainty`` — take the points whose labelled neighbours disagree most,
  the usual query-by-variance heuristic.  The best of the three on this
  response at the campaign's settings, because the error left is at the
  front.  It depends on the noise being small next to the front: where the
  noise dominates the neighbour spread it spends its labels on noise instead
  (see campaign_hpc.yaml on higher dimensions), which is why one races
  strategies rather than assuming one.
* ``random`` — sample the pool blindly: the baseline.
"""

from __future__ import annotations

# Run as a bare script by ROSE, so make sibling imports work without the
# caller having to set PYTHONPATH.
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import numpy as np
from _common import ACL_OUT, SIM_OUT, TRAIN_OUT, load, parse_args, save
from _common import rng as make_rng
from sim import SHARPNESS, respond


def _uncertainty(model, x_unlabeled: np.ndarray, y_labeled: np.ndarray) -> np.ndarray:
    """Spread of each pool point's labelled neighbours (higher = less certain)."""
    _, indices = model.kneighbors(x_unlabeled)
    return y_labeled.ravel()[indices].std(axis=1)


def _coverage(model, x_unlabeled: np.ndarray) -> np.ndarray:
    """Distance to the nearest labelled point (higher = less explored)."""
    distances, _ = model.kneighbors(x_unlabeled)
    return distances.min(axis=1)


def main() -> None:
    args = parse_args(
        strategy=(str, "coverage"),
        batch=(int, 20),
        noise=(float, 0.02),
        seed=(int, None),
        sharpness=(float, SHARPNESS),
    )
    model = load(args.workdir, TRAIN_OUT)
    (x_labeled, y_labeled), x_unlabeled = load(args.workdir, SIM_OUT)
    rng = make_rng(args.seed, args.workdir, len(x_labeled))

    take = min(args.batch, len(x_unlabeled))
    if take == 0:
        save(args.workdir, ACL_OUT, model)
        print("active learning: pool exhausted")
        return

    if args.strategy == "random":
        picked = rng.choice(len(x_unlabeled), size=take, replace=False)
    elif args.strategy == "uncertainty":
        picked = _uncertainty(model, x_unlabeled, y_labeled).argsort()[-take:]
    else:
        picked = _coverage(model, x_unlabeled).argsort()[-take:]

    x_new = x_unlabeled[picked]
    y_new = respond(x_new, args.noise, rng, args.sharpness)  # the simulation labels them
    x_labeled = np.vstack([x_labeled, x_new])
    y_labeled = np.vstack([y_labeled, y_new])

    model.fit(x_labeled, y_labeled)
    save(args.workdir, SIM_OUT, ((x_labeled, y_labeled), np.delete(x_unlabeled, picked, axis=0)))
    save(args.workdir, ACL_OUT, model)
    print(f"active learning ({args.strategy}): +{take} labelled, {len(x_labeled)} total")


if __name__ == "__main__":
    main()
