"""One AuCaM workflow per ROSE learner class.

Each builder returns a block function AuCaM launches as one workflow, which
builds a ROSE learner on **AuCaM's own** AsyncFlow engine: AuCaM passes
``flow=`` to any block declaring a ``flow`` parameter, and that is the same
argument ROSE's learners take, so ROSE's tasks register on the engine already
running the campaign.  No second engine, no nesting.

* ``make_sequential_learner`` — one learner, one iteration at a time.
* ``make_parallel_learner`` — several learners in one workflow, each yielding
  its own states (``state.learner_id``).
* ``make_algorithm_selector`` — ROSE races several algorithms and picks one.

**Steerability differs.**  The first two ``start()`` methods are async
iterators, so the block sees every iteration: it emits a score and checks for
a CANCEL signal between them.  ``AlgorithmSelector.start()`` is a plain
coroutine, so nothing is observable until it finishes.

**Score polarity.**  The criterion metric is MSE, where lower is better, but
AuCaM reads a score as higher-is-better, so a block emits
``score=-log10(mse)`` for the policy and the raw value as ``metrics["mse"]``
for a ``Goal(direction="minimize")``.  Read the goal off the metric.

**No block calls ``learner.shutdown()``.**  ROSE's is
``await self.asyncflow.shutdown()``, which tears down the engine it was handed
— here AuCaM's, shared by the whole campaign.  One workflow calling it shut
every other learner down with it.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from aucam import CampaignDecision, WorkflowReporter

logger = logging.getLogger(__name__)

# ── helpers ──────────────────────────────────────────────────────────────────


def _fit_score(mse: Any) -> float | None:
    """MSE as a higher-is-better score, or None if unusable.

    ``-log10(mse)``: one unit per decade of error, so a step of 0.02 is a 5%
    cut in MSE anywhere on the curve.  The obvious ``1/(1+mse)`` maps every
    MSE here into [0.999, 1.0], where a whole iteration of progress moves the
    score by ~0.0005 and every learner looks stalled.  None at an MSE of 0,
    which would otherwise be an unbeatable best.
    """
    try:
        value = float(mse)
    except (TypeError, ValueError):
        return None
    if value != value or value <= 0:  # NaN, or not an error measure
        return None
    return -math.log10(value)


def _register_tasks(
    learner: Any, cfg: Any, workdir: Any, algorithms: Any = None, strategy: str | None = None
) -> None:
    """Register ROSE's four task slots as shell commands.

    Everything is scoped to `workdir`, this workflow's own directory: the task
    scripts chain through pickle files, so concurrent learners sharing one
    directory would overwrite each other.
    """

    @learner.simulation_task
    async def simulation(*args, task_description={"shell": True}, **kwargs):  # noqa: B006
        return cfg.task_cmd("sim", workdir, **{**cfg.sim_kwargs(), **kwargs})

    @learner.training_task
    async def training(*args, task_description={"shell": True}, **kwargs):  # noqa: B006
        return cfg.task_cmd("train", workdir, **kwargs)

    if algorithms:
        # AlgorithmSelector: one active-learning task per competing algorithm.
        for name in algorithms:

            @learner.active_learn_task(name=name)
            async def _algo(*args, task_description={"shell": True}, _n=name, **kwargs):  # noqa: B006
                return cfg.task_cmd("active", workdir, **{**cfg.active_kwargs(_n), **kwargs})
    else:

        @learner.active_learn_task
        async def active_learn(*args, task_description={"shell": True}, **kwargs):  # noqa: B006
            return cfg.task_cmd("active", workdir, **{**cfg.active_kwargs(strategy), **kwargs})

    # ROSE's own criterion.  The configs set it equal to the campaign's goal,
    # so a learner whose surrogate is good enough stops itself, as it would
    # with no campaign manager involved.
    @learner.as_stop_criterion(metric_name=cfg.metric_name, threshold=cfg.criterion_threshold)
    async def criterion(*args, task_description={"shell": True}, **kwargs):  # noqa: B006
        return cfg.task_cmd("check_mse", workdir, **{**cfg.criterion_kwargs(), **kwargs})


async def _stream_states(
    states: Any,
    reporter: WorkflowReporter,
    wf_label: str,
) -> tuple[int, float | None]:
    """Consume a learner's IterationState stream, reporting each one.

    Returns the iterations seen and the best (lowest) MSE, and honours a
    CANCEL signal between iterations.
    """
    iterations = 0
    best: float | None = None

    async for state in states:
        signal = await reporter.poll()
        if signal is CampaignDecision.PAUSE:
            logger.info("[%s] PAUSE at iteration %s", wf_label, state.iteration)
            if await reporter.wait_for_resume() is CampaignDecision.CANCEL:
                logger.info("[%s] CANCEL while paused — stopping", wf_label)
                break
        elif signal is CampaignDecision.CANCEL:
            logger.info("[%s] CANCEL at iteration %s — stopping", wf_label, state.iteration)
            break

        iterations += 1
        mse = state.metric_value
        score = _fit_score(mse)
        if score is not None and (best is None or float(mse) < best):
            best = float(mse)

        await reporter.emit(
            score=score,
            metrics={
                "mse": float(mse) if score is not None else None,
                "best_mse": best,
                "iteration": state.iteration,
                "learner_id": getattr(state, "learner_id", 0),
                "should_stop": bool(getattr(state, "should_stop", False)),
            },
            iteration=state.iteration,
        )
        logger.info(
            "[%s] iteration %s: %s=%s (best %s)",
            wf_label,
            state.iteration,
            getattr(state, "metric_name", "metric"),
            mse,
            best,
        )

    return iterations, best


# ── the three adapters ───────────────────────────────────────────────────────


def make_sequential_learner(cfg: Any):
    """One SequentialActiveLearner per workflow."""

    async def sequential_al(reporter: WorkflowReporter, context: dict, flow) -> None:
        from rose.al.active_learner import SequentialActiveLearner  # noqa: PLC0415

        workdir = cfg.workdir(reporter.wf_id)
        learner = SequentialActiveLearner(flow)
        _register_tasks(learner, cfg, workdir, strategy=cfg.strategy_for("sequential_al"))
        # No learner.shutdown(): it would tear down AuCaM's shared engine.
        iterations, best = await _stream_states(
            learner.start(max_iter=cfg.max_iter), reporter, f"seq:{reporter.wf_id}"
        )
        logger.info(
            "[seq:%s] done after %s iterations, best mse %s", reporter.wf_id, iterations, best
        )

    return sequential_al


def make_parallel_learner(cfg: Any):
    """One ParallelActiveLearner per workflow, several learners inside it."""

    async def parallel_al(reporter: WorkflowReporter, context: dict, flow) -> None:
        from rose.al import ParallelActiveLearner  # noqa: PLC0415

        workdir = cfg.workdir(reporter.wf_id)
        learner = ParallelActiveLearner(flow)
        _register_tasks(learner, cfg, workdir, strategy=cfg.strategy_for("parallel_al"))
        # No learner.shutdown(): it would tear down AuCaM's shared engine.
        iterations, best = await _stream_states(
            learner.start(
                parallel_learners=cfg.parallel_learners,
                max_iter=cfg.max_iter,
                learner_configs=cfg.learner_configs(workdir),
            ),
            reporter,
            f"par:{reporter.wf_id}",
        )
        logger.info("[par:%s] done after %s states, best mse %s", reporter.wf_id, iterations, best)

    return parallel_al


def make_algorithm_selector(cfg: Any):
    """One AlgorithmSelector per workflow: ROSE races the algorithms itself.

    Unsteerable by design — start() returns only when it is finished, so the
    single emit below is the first and last thing AuCaM hears.  AuCaM still
    bounds what it may spend; it cannot cancel it early.
    """

    async def algo_select(reporter: WorkflowReporter, context: dict, flow) -> None:
        from rose.al.selector import AlgorithmSelector  # noqa: PLC0415

        workdir = cfg.workdir(reporter.wf_id)
        selector = AlgorithmSelector(flow)
        _register_tasks(selector, cfg, workdir, algorithms=cfg.algorithms)
        # No selector.shutdown(): it would tear down AuCaM's shared engine.
        # One directory per algorithm: ROSE runs each as its own pipeline, and
        # without this they all read and overwrite the same pickles at once.
        result = await selector.start(
            max_iter=cfg.max_iter, algorithm_configs=cfg.algorithm_configs(workdir)
        )

        best_name = result.get("best_algorithm")
        stats = result.get("best_stats") or {}
        # AlgorithmSelector stores a pipeline's criterion value under
        # "last_result" ({"iterations": n, "last_result": value}), not under
        # the metric's name.
        mse = stats.get("last_result", stats.get(cfg.metric_name, stats.get("metric_value")))
        score = _fit_score(mse)
        await reporter.emit(
            score=score,
            # best_mse as well as mse: the controller reads best_mse, which for
            # the streaming learners is the best over a run's iterations and
            # here is simply the winning pipeline's value.
            metrics={
                "mse": float(mse) if score is not None else None,
                "best_mse": float(mse) if score is not None else None,
                "best_algorithm": best_name,
                "iterations": stats.get("iterations"),
                "algorithms_tried": len(result.get("algorithm_results") or {}),
            },
            iteration=cfg.max_iter,
        )
        logger.info("[sel:%s] best algorithm %s at mse %s", reporter.wf_id, best_name, mse)

    return algo_select
