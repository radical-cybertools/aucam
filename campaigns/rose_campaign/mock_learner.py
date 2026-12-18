"""The mock learner: a learning curve per (target, strategy).

A stand-in for a real surrogate-building campaign that keeps the properties
a campaign manager acts on, without telling it how they come about:

* **Consistent per type.**  Every learner of one (target, strategy) follows
  the same curve: its error after ``n`` simulations is

      mse(n) = floor + (m0 - floor) * exp(-((n_eff - n0) / tau) ** shape)

  a stretched exponential starting at ``m0`` with ``n0`` labelled points and
  levelling off at ``floor``.  ``tau`` is set so that the curve is 5% under
  the target's bar after ``iterations_to_bar`` iterations at the reference
  batch; a strategy whose ``floor`` is above the bar never gets there.
* **Stalls.**  ``n_eff`` is ``n`` less the simulations spent in stalls:
  stretches in which a learner labels points but its error does not move,
  after which it resumes (as a real learner does while it explores a region
  that teaches it little).  Each learner has up to ``stalls`` of them, drawn
  from the run's seed and its (target, strategy), so every arm of a repeat
  sees the same ones.
* **More cpus, more simulations, sooner.**  An iteration simulates
  ``batch_per_cpu × cpus`` points side by side in ``sim_seconds``.
* **Noisy measurement.**  ROSE's criterion reads the error with lognormal
  noise (``criterion_noise``), as a criterion scored on a fixed, finite set
  does, so a learner can stop on a lucky pass.  Validation reads the true
  curve, so such a surrogate fails it.

The AuCaM controller never sees this formula: it fits a power law with a
floor (workflows.py) to what the learners report, a model of a different
shape, and the stalls fit no model.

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


SHAPE = 0.6  # the stretched exponential's exponent, unless a curve sets its own
REFERENCE_ITERATIONS = 20  # "pace 1": the pace of a curve that gets there in 20


@dataclass(frozen=True)
class Curve:
    """The error curve of one (target, strategy)."""

    m0: float  # error with n0 points
    n0: int  # points labelled at the start
    floor: float  # the error it levels off at
    tau: float  # how many points it takes to fall
    shape: float = SHAPE
    stalls: tuple = ()  # ((points labelled when it starts, length in points), ...)

    def n_eff(self, n: float) -> float:
        """Points that taught it something: n less those labelled in stalls
        (overlapping stalls count once)."""
        lost, reach = 0.0, -math.inf
        for at, length in self.stalls:  # sorted by start
            start, end = max(at, reach), min(at + length, n)
            if end > start:
                lost += end - start
            reach = max(reach, at + length)
        return max(self.n0, n - lost)

    def mse(self, n: float) -> float:
        x = (self.n_eff(n) - self.n0) / self.tau
        return self.floor + (self.m0 - self.floor) * math.exp(-(x**self.shape))


def _tau(m0: float, n0: int, floor: float, level: float, n_at: float, shape: float) -> float:
    """tau for a curve (without stalls) at `level` once `n_at` points are labelled."""
    k = -math.log((level - floor) / (m0 - floor))
    return (n_at - n0) / k ** (1 / shape)


def make_curve(
    bar: float,
    floor: float,
    iterations_to_bar: float | None,
    *,
    m0: float,
    n0: int,
    reference_batch: int,
    pace: float = 1.2,
    shape: float = SHAPE,
    stalls: tuple = (),
) -> Curve:
    """A curve that reaches `bar` after `iterations_to_bar` iterations of
    `reference_batch` points or, with None, one that levels off at `floor`
    (above the bar), falling at `pace` × the pace of one that gets there in
    REFERENCE_ITERATIONS (under 1: faster)."""
    reference = _tau(
        m0, n0, 0.2 * bar, AT_BAR * bar, n0 + reference_batch * REFERENCE_ITERATIONS, SHAPE
    )
    if iterations_to_bar is None:
        if floor <= bar:
            raise ValueError("a curve that never reaches the bar needs a floor above it")
        return Curve(m0, n0, floor, reference * pace, shape, stalls)
    if floor >= bar:
        raise ValueError("a curve that reaches the bar needs a floor below it")
    # At that iteration the error is AT_BAR × the bar: clearly under it, so
    # a learner that has really got there passes validation.
    n_bar = n0 + reference_batch * iterations_to_bar
    return Curve(m0, n0, floor, _tau(m0, n0, floor, AT_BAR * bar, n_bar, shape), shape, stalls)


def draw_stalls(
    seed: int, key: str, n0: int, most: int, length: tuple[float, float], within: float
) -> tuple:
    """Up to `most` stalls for the learner `key`, each `length` points long
    (uniform), starting anywhere in its first `within` points."""
    rng = np.random.default_rng([seed, zlib.crc32(key.encode()), 1])
    count = int(rng.integers(0, most + 1))
    return tuple(
        sorted(
            (float(rng.uniform(n0 + 30, n0 + within)), float(rng.uniform(*length)))
            for _ in range(count)
        )
    )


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
