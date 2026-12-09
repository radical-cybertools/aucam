"""The workflows: ROSE learners, a validation stage, and the two baselines.

Every builder returns a block function AuCaM launches as one workflow.  A
block builds its ROSE learner on **AuCaM's own** AsyncFlow engine: AuCaM
passes ``flow=`` to any block declaring a ``flow`` parameter, and that is the
same argument ROSE's learners take, so ROSE's tasks register on the engine
already running the campaign.  No second engine, no nesting.

Campaign mode (AuCaM steers):

* ``make_learner`` — one ``SequentialActiveLearner`` per workflow; its
  strategy and an optional warm start come from the launch context, so the
  controller decides both.  Reports every iteration and honours PAUSE,
  RESUME and CANCEL between iterations.
* ``make_validator`` — scores a converged learner's surrogate on fresh data.
  AuCaM launches it after a learner of its target converges
  (``WorkflowDependency``), with that learner's id as ``context["source"]``.

Baselines (ROSE decides, AuCaM only runs and accounts):

* ``make_selector_baseline`` — ROSE's ``AlgorithmSelector`` on one target:
  every strategy as its own pipeline, each to its own criterion or
  ``max_iter``, then ROSE picks one.
* ``make_parallel_baseline`` — ROSE's ``ParallelActiveLearner`` on one
  target, one learner per strategy, and the few lines a ROSE user writes to
  stop them all once one converges.

Both baselines score what they deliver with the same validation as campaign
mode, after the fact: they do not act on it, but the comparison counts a
surrogate as delivered only if it passes, in every arm.

**Score polarity.**  The criterion metric is MSE, where lower is better, but
AuCaM reads a score as higher-is-better, so a block emits
``score=-log10(mse)`` and the raw value under ``metrics``.  Read goals off
the metric.

**No block calls ``learner.shutdown()``.**  ROSE's is
``await self.asyncflow.shutdown()``, which tears down the engine it was handed
— here AuCaM's, shared by the whole campaign.
"""

from __future__ import annotations

import logging
import math
import pickle
from pathlib import Path
from typing import Any

from aucam import CampaignDecision, WorkflowReporter

logger = logging.getLogger(__name__)

SIM_OUT = "sim_output.pkl"  # tasks/_common.py: the labelled set and the pool

# ── helpers ──────────────────────────────────────────────────────────────────


def _fit_score(mse: Any) -> float | None:
    """MSE as a higher-is-better score, or None if unusable.

    ``-log10(mse)``: one unit per decade of error, so a step of 0.02 is a 5%
    cut in MSE anywhere on the curve.  None at an MSE of 0, which would
    otherwise be an unbeatable best.
    """
    try:
        value = float(mse)
    except (TypeError, ValueError):
        return None
    if value != value or value <= 0:  # NaN, or not an error measure
        return None
    return -math.log10(value)


def labelled(workdir: Path | str) -> int:
    """How many labelled points (simulations) a learner directory holds."""
    try:
        with open(Path(workdir) / SIM_OUT, "rb") as f:
            (x, _), _ = pickle.load(f)
        return len(x)
    except (OSError, ValueError, pickle.UnpicklingError, EOFError):
        return 0


def _register_tasks(
    learner: Any,
    cfg: Any,
    target: Any,
    workdir: Path,
    *,
    strategy: str | None = None,
    algorithms: list[str] | None = None,
    warm_start: str | None = None,
) -> None:
    """Register ROSE's four task slots as shell commands for one target.

    Everything is scoped to `workdir`, this workflow's own directory: the
    task scripts chain through pickle files, so learners sharing one
    directory would overwrite each other.  A LearnerConfig may point a
    learner at a subdirectory, and the strategy, and wins.
    """

    @learner.simulation_task
    async def simulation(*args, task_description={"shell": True}, **kwargs):  # noqa: B006
        return cfg.task_cmd("sim", workdir, **{**cfg.sim_kwargs(target, warm_start), **kwargs})

    @learner.training_task
    async def training(*args, task_description={"shell": True}, **kwargs):  # noqa: B006
        return cfg.task_cmd("train", workdir, **kwargs)

    if algorithms:
        # AlgorithmSelector: one active-learning task per competing algorithm.
        for name in algorithms:

            @learner.active_learn_task(name=name)
            async def _algo(*args, task_description={"shell": True}, _n=name, **kwargs):  # noqa: B006
                return cfg.task_cmd(
                    "active", workdir, **{**cfg.active_kwargs(target, _n), **kwargs}
                )
    else:

        @learner.active_learn_task
        async def active_learn(*args, task_description={"shell": True}, **kwargs):  # noqa: B006
            return cfg.task_cmd(
                "active", workdir, **{**cfg.active_kwargs(target, strategy), **kwargs}
            )

    # ROSE's own stop criterion, at the target's bar: a learner whose
    # surrogate is good enough stops itself, in every arm.
    @learner.as_stop_criterion(metric_name=cfg.metric_name, threshold=target.mse_threshold)
    async def criterion(*args, task_description={"shell": True}, **kwargs):  # noqa: B006
        return cfg.task_cmd("check_mse", workdir, **{**cfg.criterion_kwargs(target), **kwargs})


async def _validate(flow: Any, cfg: Any, target: Any, model_dir: Path | str) -> float | None:
    """Run tasks/validate.py on `model_dir` as a task on the campaign's engine."""

    async def validation(*args, task_description={"shell": True}):  # noqa: B006
        return cfg.task_cmd("validate", model_dir, **cfg.validate_kwargs(target))

    out = await flow.executable_task(validation)()
    try:
        return float(str(out).strip().splitlines()[-1])
    except (ValueError, IndexError):
        logger.warning("[validate] %s: unreadable output %r", model_dir, out)
        return None


# ── campaign mode ────────────────────────────────────────────────────────────


def make_learner(cfg: Any, target: Any):
    """One SequentialActiveLearner per workflow, on `target`.

    ``context`` (from the controller's LaunchRequest): ``strategy``, and
    ``warm_start`` — another learner's directory to start from instead of a
    fresh draw, so simulations already paid for are reused.
    """

    async def learner_block(reporter: WorkflowReporter, context: dict, flow) -> None:
        from rose.al.active_learner import SequentialActiveLearner  # noqa: PLC0415

        rose = cfg.rose
        strategy = context.get("strategy") or rose.strategies[0]
        warm = context.get("warm_start")
        workdir = rose.workdir(reporter.wf_id)
        inherited = labelled(warm) if warm else 0
        tag = f"{target.name}/{strategy}:{reporter.wf_id}"

        learner = SequentialActiveLearner(flow)
        _register_tasks(learner, rose, target, workdir, strategy=strategy, warm_start=warm)
        common = {"target": target.name, "strategy": strategy, "warm_start": warm}

        best: float | None = None
        iterations = 0
        # No learner.shutdown(): it would tear down AuCaM's shared engine.
        async for state in learner.start(max_iter=rose.max_iter):
            iterations += 1
            mse = state.metric_value
            score = _fit_score(mse)
            if score is not None and (best is None or float(mse) < best):
                best = float(mse)
            await reporter.emit(
                score=_fit_score(best),
                metrics={
                    **common,
                    "mse": float(mse) if score is not None else None,
                    "best_mse": best,
                    "iteration": iterations,
                    "should_stop": bool(state.should_stop),
                },
                iteration=iterations,
            )
            logger.info("[%s] iteration %s: mse=%s (best %s)", tag, iterations, mse, best)
            if state.should_stop:
                break  # ROSE's criterion met; leave before polling for signals

            signal = await reporter.poll()
            if signal is CampaignDecision.PAUSE:
                logger.info("[%s] PAUSE after iteration %s", tag, iterations)
                signal = await reporter.wait_for_resume()
            if signal is CampaignDecision.CANCEL:
                logger.info("[%s] CANCEL after iteration %s", tag, iterations)
                break

        # The last report is the workflow's final_metrics.
        await reporter.emit(
            score=_fit_score(best),
            metrics={
                **common,
                "best_mse": best,
                "iteration": iterations,
                "workdir": str(workdir),
                "labelled": labelled(workdir),
                "new_labels": max(0, labelled(workdir) - inherited),
            },
            iteration=iterations,
        )

    learner_block.__name__ = f"learn_{target.name}"
    return learner_block


def make_validator(cfg: Any, target: Any):
    """Score the surrogate of the learner that released this workflow."""

    async def validator_block(reporter: WorkflowReporter, context: dict, flow) -> None:
        source = context.get("source")
        model_dir = cfg.rose.workdir(source)
        val = await _validate(flow, cfg.rose, target, model_dir)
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
            "[validate %s] %s: %s (bar %s) — %s",
            target.name,
            source,
            val,
            target.mse_threshold,
            "passed" if val is not None and val <= target.mse_threshold else "FAILED",
        )

    validator_block.__name__ = f"validate_{target.name}"
    return validator_block


# ── baselines ────────────────────────────────────────────────────────────────


def make_selector_baseline(cfg: Any, target: Any):
    """ROSE's AlgorithmSelector on one target.

    Every strategy runs as its own pipeline until its criterion is met or
    ``max_iter``; then ROSE picks the one with the fewest iterations (ties:
    lowest final metric).  Nothing is observable until it returns.
    """

    async def selector_block(reporter: WorkflowReporter, context: dict, flow) -> None:
        from rose.al.selector import AlgorithmSelector  # noqa: PLC0415

        rose = cfg.rose
        workdir = rose.workdir(reporter.wf_id)
        selector = AlgorithmSelector(flow)
        _register_tasks(selector, rose, target, workdir, algorithms=rose.strategies)
        configs = {s: rose.own_dir_config(workdir / f"algo-{s}") for s in rose.strategies}
        # No selector.shutdown(): it would tear down AuCaM's shared engine.
        result = await selector.start(max_iter=rose.max_iter, algorithm_configs=configs)

        chosen = result.get("best_algorithm")
        stats = result.get("best_stats") or {}
        # AlgorithmSelector keeps a pipeline's criterion value as "last_result".
        mse = stats.get("last_result")
        model_dir = workdir / f"algo-{chosen}"
        val = await _validate(flow, rose, target, model_dir)
        iterations = {
            s: (r or {}).get("iterations")
            for s, r in (result.get("algorithm_results") or {}).items()
        }
        await reporter.emit(
            score=_fit_score(val),
            metrics={
                "target": target.name,
                "strategy": chosen,
                "best_mse": mse,
                "val_mse": val,
                "iterations_by_strategy": iterations,
                "iteration": sum(n or 0 for n in iterations.values()),
                "labelled": sum(labelled(workdir / f"algo-{s}") for s in rose.strategies),
                "new_labels": sum(labelled(workdir / f"algo-{s}") for s in rose.strategies),
            },
        )
        logger.info("[select %s] chose %s: mse %s, validated %s", target.name, chosen, mse, val)

    selector_block.__name__ = f"select_{target.name}"
    return selector_block


def make_parallel_baseline(cfg: Any, target: Any):
    """ROSE's ParallelActiveLearner on one target, stopped at the first success.

    One learner per strategy.  The ``break`` below is all a ROSE user needs
    to end every learner once one converges: ROSE closes the stream and stops
    the others.  This is ROSE doing everything it can for itself.
    """

    async def parallel_block(reporter: WorkflowReporter, context: dict, flow) -> None:
        from rose.al import ParallelActiveLearner  # noqa: PLC0415

        rose = cfg.rose
        workdir = rose.workdir(reporter.wf_id)
        learner = ParallelActiveLearner(flow)
        _register_tasks(learner, rose, target, workdir)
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
        model_dir = dirs[winner] if winner is not None else dirs[0]
        val = await _validate(flow, rose, target, model_dir)
        await reporter.emit(
            score=_fit_score(val),
            metrics={
                "target": target.name,
                "strategy": rose.strategies[winner] if winner is not None else None,
                "best_mse": best.get(winner) if winner is not None else None,
                "val_mse": val,
                "iteration": states,
                "labelled": sum(labelled(d) for d in dirs),
                "new_labels": sum(labelled(d) for d in dirs),
            },
            iteration=states,
        )
        logger.info(
            "[parallel %s] %s: mse %s, validated %s",
            target.name,
            rose.strategies[winner] if winner is not None else None,
            best.get(winner) if winner is not None else None,
            val,
        )

    parallel_block.__name__ = f"parallel_{target.name}"
    return parallel_block
