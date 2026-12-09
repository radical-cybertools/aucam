"""Validation task: score a finished surrogate on fresh data, print the MSE.

ROSE's stop criterion (check_mse.py) scores every iteration on one fixed set
of 500 points, and a learner stops the first time that score is under its
bar.  Stopping on the first pass on a fixed set favours surrogates that
happen to fit that set: over 40 seeds per strategy and target
(calibrate_targets.py), 34 of 249 "converged" surrogates — one in seven —
are over the bar on fresh data.

This scores the surrogate in --workdir on --n_validate points drawn
independently of that set, so the number is the surrogate's real error.
"""

from __future__ import annotations

# Run as a bare script, so make sibling imports work without the caller
# having to set PYTHONPATH.
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import numpy as np
from _common import ACL_OUT, load, parse_args
from sim import SHARPNESS, respond
from sklearn.metrics import mean_squared_error

#: Kept apart from check_mse.py's fixed evaluation seed.
VALIDATION_SEED = 4242


def main() -> None:
    args = parse_args(
        n_validate=(int, 20000), noise=(float, 0.02), seed=(int, None), sharpness=(float, SHARPNESS)
    )
    model = load(args.workdir, ACL_OUT)
    rng = np.random.default_rng([VALIDATION_SEED, args.seed or 0])
    x = rng.random((args.n_validate, getattr(model, "n_features_in_", 1)))
    y = respond(x, args.noise, rng, args.sharpness)
    print(mean_squared_error(y, model.predict(x)))


if __name__ == "__main__":
    main()
