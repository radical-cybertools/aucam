"""The workflows: ROSE learners on the mock (mock_learner.py), a validation stage,
and the ROSE baselines.

Every builder returns a block function AuCaM launches as one workflow.  A
block builds its ROSE learner on **AuCaM's own** AsyncFlow engine: AuCaM
passes ``flow=`` to any block declaring a ``flow`` parameter, the same
argument ROSE's learners take, so ROSE's tasks run on the engine already
running the campaign.  The tasks are Python functions run in-process
(``as_executable=False``): an iteration costs the mock's ``sim_seconds``
and nothing else, the same in every arm.

Campaign mode (AuCaM steers):

* ``make_learner`` — one slice of one learner (a target and a strategy): a
  ``SequentialActiveLearner`` run for ``context["iterations"]``, continuing
  from the learner's previous slice (``context["warm_start"]``), with a
  batch sized by the cpus AuCaM gave it (``context["resources"]``).  Every
  iteration it reports its error and its **improvement rate** — decades of
  error per 100 simulations, from its own best-so-far curve — which ROSE
  itself does not compute or use, and the controller kills on.
* ``make_validator`` — scores a converged slice's surrogate on fresh data
  (the true curve, without the criterion's noise).  AuCaM launches it after
  a slice meets ROSE's criterion (``WorkflowDependency``), with that slice's
  id as ``context["source"]``; the learners carry on meanwhile.

The baseline (ROSE decides, AuCaM only runs and accounts):

* ``make_parallel_baseline`` — ROSE's ``ParallelActiveLearner`` on one
  target on a fixed share of the cpus, one learner per strategy splitting
  that share's batch, and the few lines a ROSE user writes to stop them all
  once one converges.
It scores what it delivers with the same validation, after the fact.

**Score polarity.**  The criterion metric is MSE, where lower is better, but
AuCaM reads a score as higher-is-better, so a block emits
``score=-log10(mse)`` and the raw values under ``metrics``.

**No block calls ``learner.shutdown()``.**  ROSE's is
``await self.asyncflow.shutdown()``, which tears down the engine it was handed
— here AuCaM's, shared by the whole campaign.
"""

from __future__ import annotations

import asyncio
import logging
import math
from pathlib import Path
from typing import Any

import mock_learner as mock
from mock_learner import labelled

from aucam import CampaignDecision, WorkflowReporter

logger = logging.getLogger(__name__)

__all__ = [
    "labelled",
    "make_learner",
    "make_oracle_baseline",
    "make_parallel_baseline",
    "make_validator",
]


def _fit_score(mse: Any) -> float | None:
    """MSE as a higher-is-better score (-log10), or None if unusable."""
    try:
        value = float(mse)
    except (TypeError, ValueError):
        return None
    if value != value or value <= 0:
        return None
    return -math.log10(value)


def improvement_rate(history: list[tuple[int, float]], window: int = 1) -> float | None:
    """Decades of error per 100 simulations over the last `window` iterations,
    from a learner's best-so-far curve [(points labelled, best mse), ...].

    The signal the controller kills on.  Per simulation, not per iteration,
    so learners on different batch sizes compare fairly."""
    if len(history) <= window:
        return None
    (n0, m0), (n1, m1) = history[-1 - window], history[-1]
    if n1 <= n0 or m0 <= 0 or m1 <= 0:
        return None
    return 100 * math.log10(m0 / m1) / (n1 - n0)


def _register_tasks(
    learner: Any,
    cfg: Any,
    target: Any,
    workdir: Path,
    *,
    strategy: str | None = None,
    warm_start: str | None = None,
    batch: int = 10,
    threshold: float | None = None,
) -> None:
    """Register ROSE's four task slots as in-process functions on the mock.

    A LearnerConfig's kwargs (``workdir``, ``strategy``) reach every task,
    so learners inside one ParallelActiveLearner keep their own state and
    strategy.
    """
    rose = cfg

    def where(kw: dict) -> Path:
        return Path(kw.get("workdir") or workdir)

    def curve(kw: dict, default: str | None = None) -> mock.Curve:
        return target.curve(kw.get("strategy") or default or strategy, rose)

    @learner.simulation_task(as_executable=False)
    async def simulation(*args, **kw):
        return {"labelled": mock.start(where(kw), rose.n_labeled, warm_start)}

    @learner.training_task(as_executable=False)
    async def training(*args, **kw):
        return None  # the mock's error depends only on the points labelled

    async def label(kw: dict) -> dict:
        # One batch of simulations, side by side: the same time whatever
        # its size.
        await asyncio.sleep(rose.sim_seconds)
        return {"labelled": mock.add(where(kw), batch)}

    @learner.active_learn_task(as_executable=False)
    async def active_learn(*args, **kw):
        return await label(kw)

    bar = threshold if threshold is not None else target.mse_threshold

    @learner.as_stop_criterion(metric_name=rose.metric_name, threshold=bar, as_executable=False)
    async def criterion(*args, **kw):
        # ROSE's criterion: the error with the measurement's noise.
        name = kw.get("strategy") or strategy
        return mock.measured(
            curve(kw), where(kw), rose.criterion_noise, rose.seed, f"{target.name}/{name}"
        )


def validate(cfg: Any, target: Any, strategy: str, model_dir: Path | str) -> float:
    """The validation stage: the surrogate's true error, on fresh data."""
    return mock.true_error(target.curve(strategy, cfg.rose), model_dir)


# ── campaign mode ────────────────────────────────────────────────────────────


def make_learner(cfg: Any, target: Any, strategy: str):
    """One slice of the learner for (`target`, `strategy`).

    ``context``: ``iterations`` in this slice; ``warm_start``, the learner's
    previous slice to continue from (none for its first); ``criterion``,
    ROSE's threshold for this slice; ``history``, its best-so-far curve so
    far; and, from AuCaM, ``resources`` — the cpus this slice was given,
    which set its batch.
    """

    async def learner_block(reporter: WorkflowReporter, context: dict, flow) -> None:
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

        learner = SequentialActiveLearner(flow)
        _register_tasks(
            learner,
            rose,
            target,
            workdir,
            strategy=strategy,
            warm_start=warm,
            batch=batch,
            threshold=context.get("criterion"),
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
                    "mse": mse,
                    "best_mse": best,
                    "labelled": history[-1][0],
                    "improvement_rate": rate,
                    "history": history,
                    "iteration": done,
                },
                iteration=done,
            )
            if state.should_stop:
                met = True
                break  # ROSE's criterion met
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

    async def validator_block(reporter: WorkflowReporter, context: dict) -> None:
        source = context.get("source") or ""
        # The slice's id holds its workflow type, learn_<target>_<strategy>.
        prefix = f"learn_{target.name}_"
        wtype = next((p for p in source.split(".") if p.startswith(prefix)), prefix)
        strategy = wtype[len(prefix) :]
        val = validate(cfg, target, strategy, cfg.rose.workdir(source))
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


# ── baselines ────────────────────────────────────────────────────────────────


def make_parallel_baseline(cfg: Any, target: Any):
    """ROSE's ParallelActiveLearner on one target, stopped at the first success.

    One learner per strategy, sharing the target's fixed cpus.  The ``break``
    below is all a ROSE user needs to end every learner once one converges:
    ROSE closes the stream and stops the others.  This is ROSE doing
    everything it can for itself.
    """

    async def parallel_block(reporter: WorkflowReporter, context: dict, flow) -> None:
        from rose.al import ParallelActiveLearner  # noqa: PLC0415

        rose = cfg.rose
        workdir = rose.workdir(reporter.wf_id)
        cpus = float((context.get("resources") or {}).get("cpus", 1))
        batch = rose.batch_for(cpus / len(rose.strategies))
        learner = ParallelActiveLearner(flow)
        _register_tasks(learner, rose, target, workdir, batch=batch)
        dirs = [workdir / f"learner-{s}" for s in rose.strategies]
        configs = [rose.own_dir_config(d, s) for d, s in zip(dirs, rose.strategies, strict=True)]

        best: dict[int, float] = {}
        winner: int | None = None
        states = 0
        async for state in learner.start(
            parallel_learners=len(rose.strategies),
            max_iter=rose.max_iter,
            learner_configs=configs,
        ):
            states += 1
            i, mse = state.learner_id, state.metric_value
            if _fit_score(mse) is not None and float(mse) < best.get(i, math.inf):
                best[i] = float(mse)
            await reporter.emit(
                score=_fit_score(min(best.values(), default=None)),
                metrics={"target": target.name, "best_mse": min(best.values(), default=None)},
                iteration=states,
            )
            if state.should_stop:  # ── the ROSE user's early stop
                winner = i
                break

        if winner is None and best:  # nobody converged: keep the best
            winner = min(best, key=best.get)
        chosen = rose.strategies[winner] if winner is not None else rose.strategies[0]
        val = validate(cfg, target, chosen, dirs[rose.strategies.index(chosen)])
        await reporter.emit(
            score=_fit_score(val),
            metrics={
                "target": target.name,
                "strategy": chosen,
                "best_mse": best.get(winner) if winner is not None else None,
                "val_mse": val,
                "iteration": states,
                "new_labels": sum(labelled(d) for d in dirs),
            },
            iteration=states,
        )
        logger.info(
            "[parallel %s] %s after %s learner-iterations: validated %.2e (bar %s)",
            target.name,
            chosen,
            states,
            val,
            target.mse_threshold,
        )

    parallel_block.__name__ = f"parallel_{target.name}"
    return parallel_block


def best_in_hindsight(cfg: Any, target: Any) -> str:
    """The strategy that reaches `target`'s bar in the fewest iterations — known
    from the curves, which no real campaign knows in advance."""
    return min(
        cfg.rose.strategies,
        key=lambda s: target.curve(s, cfg.rose).points_to(target.mse_threshold),
    )


def make_oracle_baseline(cfg: Any, target: Any):
    """ROSE told the answer in advance: one SequentialActiveLearner on one
    target, with the strategy that is best in hindsight, on the target's
    whole share of the cpus.  Not a fair competitor — nobody knows the best
    strategy before running — but the bound on what any campaign could reach.
    """

    async def oracle_block(reporter: WorkflowReporter, context: dict, flow) -> None:
        from rose.al.active_learner import SequentialActiveLearner  # noqa: PLC0415

        rose = cfg.rose
        strategy = best_in_hindsight(cfg, target)
        workdir = rose.workdir(reporter.wf_id)
        cpus = float((context.get("resources") or {}).get("cpus", 1))
        learner = SequentialActiveLearner(flow)
        _register_tasks(
            learner, rose, target, workdir, strategy=strategy, batch=rose.batch_for(cpus)
        )
        best, done = None, 0
        async for state in learner.start(max_iter=rose.max_iter):
            done += 1
            if _fit_score(state.metric_value) is not None:
                m = float(state.metric_value)
                best = m if best is None else min(best, m)
            await reporter.emit(
                score=_fit_score(best), metrics={"target": target.name, "best_mse": best}
            )
        val = validate(cfg, target, strategy, workdir)
        await reporter.emit(
            score=_fit_score(val),
            metrics={
                "target": target.name,
                "strategy": strategy,
                "best_mse": best,
                "val_mse": val,
                "iteration": done,
                "new_labels": labelled(workdir),
            },
        )

    oracle_block.__name__ = f"oracle_{target.name}"
    return oracle_block
