"""The mock learner: a learning curve per (target, strategy).

A stand-in for a real surrogate-building campaign that keeps the three
properties a campaign manager acts on:

* **Consistent per type.**  Every learner of one (target, strategy) follows
  the same curve: its error after ``n`` simulations is

      mse(n) = floor + (m0 - floor) * (n0 / n) ** b

  starting at ``m0`` with ``n0`` labelled points.  ``b`` is set so that the
  curve is 5% under the target's bar after ``iterations_to_bar`` iterations
  at the reference batch; a strategy whose ``floor`` is above the bar never
  gets there, however long it runs.
* **More cpus, more simulations, sooner.**  An iteration simulates
  ``batch_per_cpu × cpus`` points side by side in ``sim_seconds``, so a learner
  with more cpus moves along its curve faster in the same time.
* **Noisy measurement.**  ROSE's criterion reads the error with lognormal
  noise (``criterion_noise``), as a criterion scored on a fixed, finite set
  does, so a learner can stop on a lucky pass.  Validation reads the true
  curve, so such a surrogate fails it.

A learner's state is one small JSON file in its directory — the number of
points labelled — so a slice can continue from another's directory by
copying it.
"""

from __future__ import annotations

import json
import math
import shutil
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STATE = "learner.json"
AT_BAR = 0.95  # a curve's error at its iterations_to_bar, relative to the bar


@dataclass(frozen=True)
class Curve:
    """The error curve of one (target, strategy)."""

    m0: float  # error with n0 points
    n0: int  # points labelled at the start
    floor: float  # the error it levels off at
    b: float  # how fast it falls

    def mse(self, n: float) -> float:
        return self.floor + (self.m0 - self.floor) * (self.n0 / max(n, self.n0)) ** self.b

    def points_to(self, bar: float) -> float:
        """Points it needs to reach `bar`; inf if its floor is above it."""
        if self.floor >= bar:
            return math.inf
        return self.n0 * ((self.m0 - self.floor) / (bar - self.floor)) ** (1 / self.b)


def make_curve(
    bar: float,
    floor: float,
    iterations_to_bar: float | None,
    *,
    m0: float,
    n0: int,
    reference_batch: int,
    slope: float,
) -> Curve:
    """A curve that reaches `bar` after `iterations_to_bar` iterations of
    `reference_batch` points, or, with None, one that levels off at `floor`
    (above the bar) with the given `slope`."""
    if iterations_to_bar is None:
        if floor <= bar:
            raise ValueError("a curve that never reaches the bar needs a floor above it")
        return Curve(m0, n0, floor, slope)
    if floor >= bar:
        raise ValueError("a curve that reaches the bar needs a floor below it")
    # At that iteration the error is AT_BAR × the bar: clearly under it, so
    # a learner that has really got there passes validation, rather than
    # sitting on the bar where rounding decides.
    n_bar = n0 + reference_batch * iterations_to_bar
    b = math.log((m0 - floor) / (AT_BAR * bar - floor)) / math.log(n_bar / n0)
    return Curve(m0, n0, floor, b)


# ── a learner's state, in its directory ─────────────────────────────────────


def labelled(workdir: Path | str) -> int:
    try:
        return int(json.loads((Path(workdir) / STATE).read_text())["labelled"])
    except (OSError, ValueError, KeyError):
        return 0


def start(workdir: Path | str, n0: int, warm_start: str | None = None) -> int:
    """Bootstrap a learner: from another's state, or with n0 points.  A
    learner that already has state keeps it (ROSE calls the simulation task
    every iteration)."""
    d = Path(workdir)
    d.mkdir(parents=True, exist_ok=True)
    if (d / STATE).exists():
        return labelled(d)
    if warm_start and (Path(warm_start) / STATE).exists():
        shutil.copy(Path(warm_start) / STATE, d / STATE)
    else:
        (d / STATE).write_text(json.dumps({"labelled": n0}))
    return labelled(d)


def add(workdir: Path | str, points: int) -> int:
    n = labelled(workdir) + points
    (Path(workdir) / STATE).write_text(json.dumps({"labelled": n}))
    return n


def measured(curve: Curve, workdir: Path | str, noise: float, seed: int | None, key: str) -> float:
    """ROSE's criterion: the error at this learner's point count, with noise.

    For a seed, the draw depends only on the seed, `key` (its target and
    strategy) and its point count: the same in every arm, so arms are
    compared on the same measurements, and a run can be repeated."""
    n = labelled(workdir)
    words = [seed or 0, zlib.crc32(key.encode()), n]
    rng = np.random.default_rng(words if seed is not None else None)
    return curve.mse(n) * math.exp(noise * rng.standard_normal())


def true_error(curve: Curve, workdir: Path | str) -> float:
    """Validation: the error on fresh data, without the criterion's noise."""
    return curve.mse(labelled(workdir))
