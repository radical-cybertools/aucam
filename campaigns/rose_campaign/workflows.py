"""The AuCaM campaign's workflows: slices of ROSE learners, and the validation stage.

ROSE's tasks on the mock and the validation itself are shared with the ROSE
baseline (rose_tasks.py); this file holds what only the campaign has.

Every builder returns a block function AuCaM launches as one workflow.  A
block builds its ROSE learner on **AuCaM's own** AsyncFlow engine: AuCaM
passes ``flow=`` to any block declaring a ``flow`` parameter, the same
argument ROSE's learners take, so ROSE's tasks run on the engine already
running the campaign.

* ``make_learner`` — one slice of one learner (a target and a strategy): a
  ``SequentialActiveLearner`` run for ``context["iterations"]``, continuing
  from the learner's previous slice (``context["warm_start"]``), with a
  batch sized by the cpus AuCaM gave it (``context["resources"]``).  Every
  iteration it reports its error and its curve so far (best error against
  points labelled), from which the controller fits the **floor it is
  levelling off at** (``projected_floor``), which ROSE does not compute.
* ``make_validator`` — scores a converged slice's surrogate on fresh data
  (the true curve, without the criterion's noise).  AuCaM launches it after
  a slice converges — its reading and its fitted trend both under its
  threshold (``WorkflowDependency``) — with that slice's id as
  ``context["source"]``; the other learners carry on meanwhile.

**Score polarity.**  The criterion metric is MSE, where lower is better, but
AuCaM reads a score as higher-is-better, so a block emits
``score=-log10(mse)`` and the raw values under ``metrics``.

**No block calls ``learner.shutdown()``.**  ROSE's is
``await self.asyncflow.shutdown()``, which tears down the engine it was handed
— here AuCaM's, shared by the whole campaign.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
from mock_learner import labelled
from rose_tasks import fit_score as _fit_score
from rose_tasks import register_tasks, validate

from aucam import CampaignDecision, WorkflowReporter

logger = logging.getLogger(__name__)

__all__ = [
    "fit_curve",
    "fitted_mse",
    "labelled",
    "make_learner",
    "make_validator",
    "projected_floor",
]


def improvement_rate(history: list[tuple[int, float]], window: int = 1) -> float | None:
    """Decades of error per 100 simulations over the last `window` iterations,
    from a learner's best-so-far curve [(points labelled, best mse), ...].

    Reported with every iteration, for the record; per simulation, not per
    iteration, so learners on different batch sizes compare fairly.  The
    controller decides on ``projected_floor``."""
    if len(history) <= window:
        return None
    (n0, m0), (n1, m1) = history[-1 - window], history[-1]
    if n1 <= n0 or m0 <= 0 or m1 <= 0:
        return None
    return 100 * math.log10(m0 / m1) / (n1 - n0)


def fit_curve(history: list[tuple[int, float]]) -> tuple[float, float, float] | None:
    """Fit a power law with a floor, ``mse = f + exp(a) * points**-b``, to a
    learner's best-so-far curve [(points labelled, best mse), ...]: the
    floor ``f`` of the best least-squares fit of ``log(mse - f) = a - b·log(points)``,
    and ``a``, ``b``.  None with fewer than four points.

    A common model of learning curves, and not the mock's (mock_learner.py
    draws stretched exponentials with stalls): the controller sees only
    what the learners report.
    """
    if len(history) < 4:
        return None
    n = np.array([h[0] for h in history], float)
    m = np.array([h[1] for h in history], float)
    if (m <= 0).any() or (n <= 0).any():
        return None
    x = np.vstack([np.ones_like(n), np.log(n)]).T
    best: tuple[float, float, float, float] | None = None
    for f in np.linspace(0.0, 0.98 * m.min(), 50):
        y = np.log(m - f)
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        if coef[1] >= 0:  # not falling: no curve of this shape fits
            continue
        err = float(np.sum((x @ coef - y) ** 2))
        if best is None or err < best[0]:
            best = (err, float(f), float(coef[0]), float(-coef[1]))
    return None if best is None else best[1:]


def projected_floor(history: list[tuple[int, float]]) -> float | None:
    """The error a learner's curve is levelling off at, by ``fit_curve``: the
    signal the controller kills on."""
    fit = fit_curve(history)
    return None if fit is None else fit[0]


def fitted_mse(history: list[tuple[int, float]]) -> float | None:
    """The error the fitted curve gives at the learner's last point: its
    trend, rather than one noisy reading."""
    fit = fit_curve(history)
    if fit is None:
        return None
    f, a, b = fit
    return f + math.exp(a - b * math.log(history[-1][0]))


def make_learner(cfg: Any, target: Any, strategy: str):
    """One slice of the learner for (`target`, `strategy`).

    ``context``: ``iterations`` in this slice; ``warm_start``, the learner's
    previous slice to continue from (none for its first); ``criterion``,
    the learner's threshold if stricter than the bar; ``history``, its best-so-far curve so
    far; and, from AuCaM, ``resources`` — the cpus this slice was given,
    which set its batch.
    """

    async def learner_block(flow, reporter: WorkflowReporter, context: dict) -> None:
        from rose.al.active_learner import SequentialActiveLearner  # noqa: PLC0415

        rose = cfg.rose
        warm = context.get("warm_start")
        cpus = float((context.get("resources") or {}).get("cpus", 1))
        batch = rose.batch_for(cpus)
        iterations = int(context.get("iterations") or rose.max_iter)
        workdir = rose.workdir(reporter.wf_id)
        inherited = labelled(warm) if warm else 0
        history = [tuple(h) for h in (context.get("history") or [])]
        tag = f"{target.name}/{strategy}:{reporter.wf_id}"

        threshold = float(context.get("criterion") or target.mse_threshold)
        learner = SequentialActiveLearner(flow)
        # ROSE's criterion task reads the error every iteration; its threshold
        # is 0, never met: the slice decides convergence itself, below.
        register_tasks(
            learner,
            rose,
            target,
            workdir,
            strategy=strategy,
            warm_start=warm,
            batch=batch,
            threshold=0.0,
        )
        common = {
            "target": target.name,
            "strategy": strategy,
            "warm_start": warm,
            "cpus": cpus,
            "batch": batch,
            "mse_before": context.get("mse_before"),
        }

        best = min((m for _, m in history), default=None)
        first: float | None = None
        done, met = 0, False
        # No learner.shutdown(): it would tear down AuCaM's shared engine.
        async for state in learner.start(max_iter=iterations):
            done += 1
            mse = state.metric_value
            if _fit_score(mse) is not None:
                first = float(mse) if first is None else first
                best = float(mse) if best is None else min(best, float(mse))
            history.append((labelled(workdir), best))
            rate = improvement_rate(history)
            await reporter.emit(
                score=_fit_score(best),
                metrics={
                    **common,
                    "threshold": threshold,
                    "mse": mse,
                    "best_mse": best,
                    "labelled": history[-1][0],
                    "improvement_rate": rate,
                    "history": history,
                    "iteration": done,
                },
                iteration=done,
            )
            # Converged: the reading is under the threshold, and so is the
            # trend (the fitted curve) — not on one lucky reading.
            trend = fitted_mse(history)
            if (
                _fit_score(mse) is not None
                and float(mse) <= threshold
                and trend is not None
                and trend <= threshold
            ):
                met = True
                break
            if await reporter.poll() is CampaignDecision.CANCEL:
                logger.info("[%s] CANCEL after iteration %s", tag, done)
                break

        # The last report is the workflow's final_metrics.
        await reporter.emit(
            score=_fit_score(best),
            metrics={
                **common,
                "best_mse": best,
                "first_mse": first,
                "criterion_met": met,
                "iteration": done,
                "history": history,
                "improvement_rate": improvement_rate(history),
                "workdir": str(workdir),
                "labelled": labelled(workdir),
                "new_labels": max(0, labelled(workdir) - inherited),
            },
            iteration=done,
        )

    learner_block.__name__ = f"learn_{target.name}_{strategy}"
    return learner_block


def make_validator(cfg: Any, target: Any):
    """Score the surrogate of the slice that released this workflow."""

    async def validator_block(flow, reporter: WorkflowReporter, context: dict) -> None:
        @flow.function_task
        async def validate_task(strategy: str, workdir) -> float:
            return validate(cfg.rose, target, strategy, workdir)

        source = context.get("source") or ""
        # The slice's id holds its workflow type, learn_<target>_<strategy>.
        prefix = f"learn_{target.name}_"
        wtype = next((p for p in source.split(".") if p.startswith(prefix)), prefix)
        strategy = wtype[len(prefix) :]
        val = await validate_task(strategy, cfg.rose.workdir(source))
        await reporter.emit(
            score=_fit_score(val),
            metrics={
                "target": target.name,
                "source": source,
                "val_mse": val,
                f"val_mse_{target.name}": val,  # what the target's Goal reads
            },
        )
        logger.info(
            "[validate %s] %s: %.2e (bar %s) — %s",
            target.name,
            source,
            val,
            target.mse_threshold,
            "passed" if val <= target.mse_threshold else "FAILED",
        )

    validator_block.__name__ = f"validate_{target.name}"
    return validator_block
