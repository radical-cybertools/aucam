"""Measure the targets and the campaign's cancel rule offline, without ROSE.

    python calibrate_targets.py            # 40 seeds, about a minute

The same k-NN surrogate, strategies, response and scoring as tasks/, run as
plain loops, so 40 seeds per strategy and target take a minute instead of
hours.  It prints the numbers campaign.yaml's settings come from:

1. per target and strategy: how many learners meet the target's bar within
   max_iter, at which iteration on average, and how many of those fail the
   validation stage (fresh data, tasks/validate.py) although ROSE's criterion
   (one fixed set, tasks/check_mse.py) passed them;
2. the dominance rule (controller.probe_iterations, dominance_factor): over
   the same seeds, learner-iterations used per target with the rule against
   stopping at the first success alone, and on how many targets the rule
   cancels the learner that would have converged.
"""

from __future__ import annotations

import itertools
import statistics
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent / "tasks"))
from config import load_campaign  # noqa: E402
from sim import respond  # noqa: E402

CRITERION_SEED = 20260101  # tasks/check_mse.py
K = 5  # tasks/train.py


def learn(target, strategy: str, seed: int, rose) -> tuple[list[float], list[float]]:
    """Best-so-far criterion MSE and the validation MSE after each iteration."""
    rng = np.random.default_rng(seed)
    x = rng.random((rose.n_labeled, 1))
    y = respond(x, rose.noise, rng, target.sharpness)
    pool = rng.random((rose.pool, 1))
    e = np.random.default_rng(CRITERION_SEED)
    xe = e.random((rose.n_eval, 1))
    ye = respond(xe, rose.noise, e, target.sharpness)
    v = np.random.default_rng(seed + 10**6)
    xv = v.random((rose.n_validate, 1))
    yv = respond(xv, rose.noise, v, target.sharpness)

    model = KNeighborsRegressor(K).fit(x, y)
    crit, val = [], []
    for _ in range(rose.max_iter):
        if strategy == "random":
            pick = rng.choice(len(pool), rose.batch, replace=False)
        elif strategy == "uncertainty":
            _, idx = model.kneighbors(pool)
            pick = y.ravel()[idx].std(axis=1).argsort()[-rose.batch :]
        else:  # coverage
            dist, _ = model.kneighbors(pool)
            pick = dist.min(axis=1).argsort()[-rose.batch :]
        xn = pool[pick]
        x = np.vstack([x, xn])
        y = np.vstack([y, respond(xn, rose.noise, rng, target.sharpness)])
        pool = np.delete(pool, pick, axis=0)
        model.fit(x, y)
        crit.append(float(((model.predict(xe) - ye) ** 2).mean()))
        val.append(float(((model.predict(xv) - yv) ** 2).mean()))
    return crit, val


def first_under(curve: list[float], bar: float) -> int | None:
    return next((i + 1 for i, m in enumerate(curve) if m <= bar), None)


def main(seeds: int = 40) -> None:
    cfg = load_campaign()
    rose, strategies = cfg.rose, cfg.rose.strategies
    runs = {
        (t.name, s, k): learn(t, s, 1000 * k + i, rose)
        for t in cfg.targets
        for i, s in enumerate(strategies)
        for k in range(seeds)
    }

    print(f"1. Reaching the bar in {rose.max_iter} iterations, {seeds} seeds each")
    print(f"   {'target':8}{'strategy':13}{'reach':>7}{'first at':>10}{'fail validation':>17}")
    for t in cfg.targets:
        for s in strategies:
            firsts, fails = [], 0
            for k in range(seeds):
                crit, val = runs[(t.name, s, k)]
                n = first_under(crit, t.mse_threshold)
                if n is not None:
                    firsts.append(n)
                    fails += val[n - 1] > t.mse_threshold
            at = f"{statistics.fmean(firsts):.1f}" if firsts else "-"
            print(f"   {t.name:8}{s:13}{len(firsts):>4}/{seeds}{at:>10}{fails:>11}/{len(firsts)}")

    c = cfg.controller
    print("\n2. The dominance rule: learner-iterations per target, and targets lost")
    print("   (all strategies start together; a target stops at its first success)")
    grid = sorted(
        {(c.probe_iterations, c.dominance_factor), *itertools.product((3, 5), (2.0, 3.0))}
    )
    for probe, factor in grid:
        used = base = lost = base_lost = 0
        for t in cfg.targets:
            for k in range(seeds):
                best = {
                    s: np.minimum.accumulate(runs[(t.name, s, k)][0]).tolist() for s in strategies
                }
                first = {s: first_under(best[s], t.mse_threshold) for s in strategies}
                done = min((n for n in first.values() if n), default=None)
                base += len(strategies) * (done or rose.max_iter)
                base_lost += done is None
                alive = set(strategies)
                for i in range(1, rose.max_iter + 1):
                    used += len(alive)
                    if any(first[s] == i for s in alive):
                        break
                    if i >= probe:
                        for s in sorted(alive):
                            ref = min(best[o][i - 1] for o in strategies if o != s)
                            if len(alive) > 1 and best[s][i - 1] > factor * ref:
                                alive.discard(s)
                else:
                    lost += 1
        n = len(cfg.targets) * seeds
        mark = (
            "  <- campaign.yaml"
            if (probe, factor) == (c.probe_iterations, c.dominance_factor)
            else ""
        )
        print(
            f"   probe {probe}, factor {factor}: {used / n:5.1f} vs {base / n:5.1f} "
            f"({1 - used / base:.0%} fewer); targets not reached {lost}/{n} vs {base_lost}/{n}{mark}"
        )


if __name__ == "__main__":
    main()
