"""Training task: fit the surrogate on whatever is labelled so far.

A k-nearest-neighbour regressor: non-parametric, so held-out error keeps
improving as active learning adds points, which is what gives AuCaM a signal
to steer on.
"""

from __future__ import annotations

# Run as a bare script by ROSE, so make sibling imports work without the
# caller having to set PYTHONPATH.
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

from _common import SIM_OUT, TRAIN_OUT, load, parse_args, save
from sklearn.metrics import mean_squared_error
from sklearn.neighbors import KNeighborsRegressor


def main() -> None:
    args = parse_args(neighbors=(int, 5))
    (x_labeled, y_labeled), _ = load(args.workdir, SIM_OUT)
    k = max(1, min(args.neighbors, len(x_labeled)))
    model = KNeighborsRegressor(n_neighbors=k)
    model.fit(x_labeled, y_labeled)
    mse = mean_squared_error(y_labeled, model.predict(x_labeled))
    save(args.workdir, TRAIN_OUT, model)
    print(f"training: k={k} on {len(x_labeled)} samples, in-sample mse {mse:.6f}")


if __name__ == "__main__":
    main()
