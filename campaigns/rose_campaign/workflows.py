"""ROSE AuCaM adapters — ROSE learners run as AuCaM campaign workflows.

Each adapter returns a block function that AuCaM launches as one workflow.
The block builds a ROSE learner on **AuCaM's own** AsyncFlow engine: AuCaM
passes ``flow=`` to any block that declares a ``flow`` parameter
(``_wants_flow`` in src/aucam/campaign.py), and that is the same argument
ROSE's learners take, so ROSE's simulation / training / active-learning
tasks register on the engine already running the campaign.  No second
engine, no nesting.

Three flavors, one workflow type each:

* ``make_sequential_learner`` — ``SequentialActiveLearner``: one learner,
  one iteration at a time.
* ``make_parallel_learner`` — ``ParallelActiveLearner``: several learners
  inside one workflow, each yielding its own states (``state.learner_id``).
* ``make_algorithm_selector`` — ``AlgorithmSelector``: several AL algorithms
  race and ROSE picks the best.

**Steerability differs, and that is the point of experiment 3.**  The first
two ``start()`` methods are async iterators, so the block sees every
iteration: it emits a score AuCaM can act on and checks for a CANCEL signal
between iterations.  ``AlgorithmSelector.start()`` is a plain coroutine
returning a dict, so there is nothing to observe until it is finished: AuCaM
can bound its spending but cannot cancel it early or steer it.

**Score polarity.**  ROSE's criterion metric here is MSE, where lower is
better, but AuCaM's scheduling policy and cancel rules read the score as
higher-is-better.  So the block emits ``score=1/(1+mse)`` (bounded, rises as
the surrogate improves) for the policy, and the raw value as
``metrics["mse"]`` for a ``Goal(..., direction="minimize")``.  Read the goal
off the metric, never off the score.
"""

from __future__ import annotations

import logging
from typing import Any

from src.aucam import CampaignDecision, WorkflowReporter

logger = logging.getLogger(__name__)

#: Why no adapter calls ``learner.shutdown()``.
#:
#: ROSE's ``Learner.shutdown()`` is ``await self.asyncflow.shutdown()`` — it
#: tears down the engine it was handed, and here that engine is AuCaM's, shared
#: by every workflow in the campaign.  Calling it from one workflow shut the
#: whole campaign's engine down and every other learner was cancelled with it.
#: AuCaM shuts its own engine down when the campaign ends; a learner that
#: borrowed it must leave it alone.
_NO_SHUTDOWN = True


# ── helpers ──────────────────────────────────────────────────────────────────


def _fit_score(mse: Any) -> float | None:
    """MSE as a higher-is-better score in (0, 1], or None if unusable.

    1/(1+mse): 1.0 for a perfect fit, falling towards 0 as error grows.
    """
    try:
        value = float(mse)
    except (TypeError, ValueError):
        return None
    if value != value or value < 0:  # NaN, or a metric that cannot be an error
        return None
    return 1.0 / (1.0 + value)


def _register_tasks(learner: Any, cfg: Any, workdir: Any, algorithms: Any = None) -> None:
    """Register ROSE's four task slots as shell commands.

    `cfg.task_cmd` builds each command line, so the same adapters serve the
    laptop and Delta configurations unchanged.  Everything is scoped to
    `workdir` — this workflow's own directory — because the task scripts chain
    through pickle files and concurrent learners would otherwise overwrite
    each other's state.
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
            return cfg.task_cmd("active", workdir, **{**cfg.active_kwargs(), **kwargs})

    @learner.as_stop_criterion(metric_name=cfg.metric_name, threshold=cfg.mse_threshold)
    async def criterion(*args, task_description={"shell": True}, **kwargs):  # noqa: B006
        return cfg.task_cmd("check_mse", workdir, **kwargs)


async def _stream_states(
    states: Any,
    reporter: WorkflowReporter,
    wf_label: str,
) -> tuple[int, float | None]:
    """Consume a learner's IterationState stream, reporting each one.

    Returns the number of iterations seen and the best (lowest) MSE.
    Honours a CANCEL signal between iterations: AuCaM gives the workflow its
    type's cancel_grace_s to return of its own accord before cancelling it.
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
        _register_tasks(learner, cfg, workdir)
        # No learner.shutdown(): see _NO_SHUTDOWN below.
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
        _register_tasks(learner, cfg, workdir)
        # No learner.shutdown(): see _NO_SHUTDOWN below.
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
        # No selector.shutdown(): see _NO_SHUTDOWN below.
        result = await selector.start(max_iter=cfg.max_iter)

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
            # the streaming flavours is the best over a run's iterations and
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
