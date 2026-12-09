"""Stop-criterion task: print the held-out MSE and nothing else.

ROSE reads this task's stdout as the criterion metric (`float(result)` in
rose/learner.py), so the bare number is the whole contract — no label, no
formatting, no second line.  Held-out, not in-sample: an in-sample error on a
k-NN fit falls towards zero whatever the surrogate has actually learned.
"""

from __future__ import annotations

# Run as a bare script by ROSE, so make sibling imports work without the
# caller having to set PYTHONPATH.
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import numpy as np
from _common import ACL_OUT, load, parse_args
from sim import SHARPNESS, respond
from sklearn.metrics import mean_squared_error


def main() -> None:
    args = parse_args(
        n_eval=(int, 500), noise=(float, 0.02), seed=(int, 20260101), sharpness=(float, SHARPNESS)
    )
    model = load(args.workdir, ACL_OUT)
    # A fixed evaluation set, so the metric moves with the surrogate and not
    # with the draw: AuCaM reads this number as progress.
    rng = np.random.default_rng(args.seed)
    x = rng.random((args.n_eval, getattr(model, "n_features_in_", 1)))
    y = respond(x, args.noise, rng, args.sharpness)
    print(mean_squared_error(y, model.predict(x)))


if __name__ == "__main__":
    main()
