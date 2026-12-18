"""ROSE's tasks on the mock learner, and the validation stage — shared by
both ways of running the campaign:

* ``run_rose_baseline.py`` — ROSE alone, as a user ran it before AuCaM;
* ``run_campaign.py`` — the same learners, steered by AuCaM.

Nothing here imports AuCaM.  The tasks are Python functions run in-process
(``as_executable=False``): an iteration costs the mock's ``sim_seconds`` and
nothing else, the same in both.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import mock_learner as mock

__all__ = ["fit_score", "register_tasks", "validate"]


def fit_score(mse: Any) -> float | None:
    """MSE as a higher-is-better score (-log10), or None if unusable."""
    try:
        value = float(mse)
    except (TypeError, ValueError):
        return None
    if value != value or value <= 0:
        return None
    return -math.log10(value)


def register_tasks(
    learner: Any,
    rose: Any,
    target: Any,
    workdir: Path,
    *,
    strategy: str | None = None,
    warm_start: str | None = None,
    batch: int = 10,
    threshold: float | None = None,
) -> None:
    """Register ROSE's four task slots on `learner` as in-process functions
    on the mock.

    ``rose`` is the ``RoseConfig``; ``threshold`` is ROSE's stop criterion
    (the target's bar unless given).  A LearnerConfig's kwargs (``workdir``,
    ``strategy``) reach every task, so learners inside one
    ParallelActiveLearner keep their own state and strategy.
    """

    def where(kw: dict) -> Path:
        return Path(kw.get("workdir") or workdir)

    def curve(kw: dict) -> mock.Curve:
        return target.curve(kw.get("strategy") or strategy, rose)

    @learner.simulation_task(as_executable=False)
    async def simulation(*args, **kw):
        return {"labelled": mock.start(where(kw), rose.n_labeled, warm_start)}

    @learner.training_task(as_executable=False)
    async def training(*args, **kw):
        return None  # the mock's error depends only on the points labelled

    @learner.active_learn_task(as_executable=False)
    async def active_learn(*args, **kw):
        # One batch of simulations, side by side: the same time whatever
        # its size.
        await asyncio.sleep(rose.sim_seconds)
        return {"labelled": mock.add(where(kw), batch)}

    bar = threshold if threshold is not None else target.mse_threshold

    @learner.as_stop_criterion(metric_name=rose.metric_name, threshold=bar, as_executable=False)
    async def criterion(*args, **kw):
        # ROSE's criterion: the error with the measurement's noise.
        name = kw.get("strategy") or strategy
        return mock.measured(
            curve(kw), where(kw), rose.criterion_noise, rose.seed, f"{target.name}/{name}"
        )


def validate(rose: Any, target: Any, strategy: str, model_dir: Path | str) -> float:
    """The validation stage: the surrogate's true error, on fresh data."""
    return mock.true_error(target.curve(strategy, rose), model_dir)
