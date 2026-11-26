"""Campaign controller for the ROSE campaign: goals, observation, decisions.

One controller serves all three experiments; `experiment` decides which goals
it declares and how it judges a learner.

Goal metrics come from the ROSE adapters in workflows.py, which emit
``metrics["mse"]`` (the criterion value, lower is better) alongside a
higher-is-better ``score``.  Goals therefore read ``mse`` with
``direction="minimize"`` and never the score.
"""

from __future__ import annotations

import logging
from typing import Any

from src.aucam import CampaignController, Goal, WorkflowResult

logger = logging.getLogger(__name__)

#: The three ROSE flavours, as workflow type names.
SEQUENTIAL = "sequential_al"
PARALLEL = "parallel_al"
SELECTOR = "algo_select"

#: Which types AuCaM can actually steer: their learners stream an
#: IterationState per iteration, so AuCaM sees progress and can cancel.
#: AlgorithmSelector returns only when finished (see workflows.py).
STEERABLE = (SEQUENTIAL, PARALLEL)


class RoseController(CampaignController):
    """Tracks surrogate quality per workflow type and declares the goals."""

    def __init__(self, cfg: Any, experiment: int = 1) -> None:
        super().__init__()
        self.cfg = cfg
        self.experiment = experiment
        self.best_mse: dict[str, float] = {}  # workflow type → best seen
        self.converged: list[str] = []  # workflow ids that reached the bar
        # Not "completed": the base class keeps that name for its own
        # dict[workflow_type, int], and shadowing it with an int silently
        # disabled its counters (on_complete skips a counter that is not a
        # dict) while counting cancelled learners as finished.
        self.succeeded = 0

    # ── goals ────────────────────────────────────────────────────────────────

    def goals(self) -> list[Goal]:
        threshold = self.cfg.rose.mse_threshold

        if self.experiment == 2:
            # A quality bar rather than a count of finishers: N learners must
            # each have driven the surrogate below the error threshold.
            return [
                Goal(
                    name="converged_surrogates",
                    metric="mse",
                    threshold=threshold,
                    direction="minimize",
                    count=self.cfg.controller.converged_n,
                )
            ]

        if self.experiment == 3:
            # Only the steerable flavours count: the question is whether
            # AuCaM's own steering reaches the bar, so ROSE's AlgorithmSelector
            # running alongside must not satisfy the goal on its behalf.
            return [
                Goal(
                    name="steered_quality",
                    metric="mse",
                    threshold=threshold,
                    direction="minimize",
                    workflows=STEERABLE,
                )
            ]

        # Experiment 1: any learner reaching the bar ends the campaign; the
        # controller's own goal_n (below) ends it if none does.
        return [Goal(name="quality", metric="mse", threshold=threshold, direction="minimize")]

    def is_goal_reached(self) -> bool:
        """Experiment 1 also ends once goal_n learners have finished."""
        if self.experiment == 1:
            return self.succeeded >= self.cfg.controller.goal_n
        return super().is_goal_reached()

    # ── observation and decisions ───────────────────────────────────────────

    def observe(self, **kwargs) -> dict:
        obs = super().observe(**kwargs)
        # Published so a goal with source="observation" (or a decide() rule)
        # can read the campaign's best surrogate so far.
        if self.best_mse:
            obs["best_mse"] = min(self.best_mse.values())
            obs["best_mse_by_type"] = dict(self.best_mse)
        obs["converged"] = len(self.converged)
        return obs

    def on_complete(self, result: WorkflowResult) -> None:
        super().on_complete(result)
        if result.returncode == 0:
            self.succeeded += 1  # a cancelled learner has not met anything
        mse = (result.final_metrics or {}).get("best_mse")
        if isinstance(mse, (int, float)):
            wf_type = result.workflow_type
            previous = self.best_mse.get(wf_type)
            if previous is None or mse < previous:
                self.best_mse[wf_type] = float(mse)
            # Deliberately regardless of returncode: a learner that drove its
            # surrogate under the threshold and was then cancelled — because
            # the campaign had what it needed — did converge.  So `converged`
            # can exceed `succeeded`, which counts only clean finishers.
            if mse <= self.cfg.rose.mse_threshold:
                self.converged.append(result.workflow_id)
        logger.info(
            "[ROSE] %s ended (rc=%s): best mse %s — campaign best %s, converged %s",
            result.workflow_type,
            result.returncode,
            mse,
            self.best_mse,
            len(self.converged),
        )

    def get_summary(self) -> dict:
        return {
            "experiment": self.experiment,
            "succeeded": self.succeeded,
            "completed": dict(self.completed),
            "cancelled": dict(self.cancelled),
            "failed": dict(self.failed),
            "converged": len(self.converged),
            "best_mse_by_type": dict(self.best_mse),
            "best_mse": min(self.best_mse.values()) if self.best_mse else None,
        }
