"""Campaign controller for the ROSE campaign: goals, rules, observation.

One controller serves both campaigns.  `mode` sets two things that sound like
one — the launch rules (a LaunchRule per type, which keeps requesting learners
so there is always more work than capacity) and the goal (a surrogate under
`rose.mse_threshold`, which ends the campaign):

* ``"goals"``  — both: request learners until the science is good enough.
* ``"none"``   — neither: a single batch, ending when it has finished.
* ``"budget"`` — launch rules only: nothing stops it but the allocation.

The scheduling policy belongs to the spec, not here.

workflows.py emits ``metrics["mse"]`` (lower is better) alongside a
higher-is-better ``score``, so goals read ``mse`` with
``direction="minimize"``.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from aucam import (
    CampaignController,
    Goal,
    LaunchRule,
    WorkflowResult,
)

logger = logging.getLogger(__name__)

#: The three ROSE learner types, as workflow type names.
SEQUENTIAL = "sequential_al"
PARALLEL = "parallel_al"
SELECTOR = "algo_select"
TYPES = (SEQUENTIAL, PARALLEL, SELECTOR)

#: The three modes, as described in the module docstring.
MODES = ("goals", "budget", "none")


def quality_reward(cfg: Any) -> Any:
    """A ``BanditSchedulingPolicy`` reward built on surrogate quality.

    AuCaM's default reward is throughput, which cannot separate these types:
    with no cancellations and no failures every one scores 1.0.  This scores
    where the surrogate landed instead — 0.0 at or above the goal threshold,
    1.0 at the noise floor (noise², the best any surrogate can score on noisy
    held-out data), log-spaced between.  A failed run scores 0.0; a cancelled
    one is scored on the best surrogate it had reported, since a learner
    stopped because the campaign was done still did the work.

    The span used to be measured to ``criterion_threshold``, which the configs
    set equal to ``mse_threshold``: the span was zero and every learner scored
    0.0, so the bandit had nothing to learn from.
    """
    floor = cfg.rose.noise**2
    span = math.log10(cfg.rose.mse_threshold / floor) if floor > 0 else 0.0

    def reward(result: WorkflowResult) -> float:
        if result.returncode is not None and result.returncode > 0:
            return 0.0
        mse = (result.final_metrics or {}).get("best_mse")
        try:
            value = float(mse)
        except (TypeError, ValueError):
            return 0.0
        if value <= 0 or span <= 0:
            return 0.0
        return max(0.0, min(1.0, math.log10(cfg.rose.mse_threshold / value) / span))

    return reward


class RoseController(CampaignController):
    """Tracks surrogate quality per learner type and declares goals and rules."""

    def __init__(
        self,
        cfg: Any,
        *,
        mode: str = "goals",
        only: tuple[str, ...] = TYPES,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.cfg = cfg
        self.mode = mode
        self.use_goals = mode == "goals"
        self.only = only

        rules: list[Any] = [] if mode == "none" else [LaunchRule(t) for t in only]
        super().__init__(rules=rules)

        self.best_mse: dict[str, float] = {}  # learner type → best seen
        self.converged: list[str] = []  # workflow ids that reached the threshold
        self.succeeded = 0
        self.records: list[dict] = []

    # ── goals ────────────────────────────────────────────────────────────────

    def goals(self) -> list[Goal]:
        if not self.use_goals:
            return []
        return [
            Goal(
                name="quality",
                metric="mse",
                threshold=self.cfg.rose.mse_threshold,
                direction="minimize",
            )
        ]

    def is_goal_reached(self) -> bool:
        """Also end after goal_n finishers, so a run that never reaches the
        threshold still terminates."""
        if not self.use_goals:
            return False
        return self.succeeded >= self.cfg.controller.goal_n

    # ── observation and bookkeeping ─────────────────────────────────────────

    def observe(self, **kwargs) -> dict:
        obs = super().observe(**kwargs)

        # Publish under the name the Goal reads ("mse"), from running
        # learners as well as finished ones.  Without the running ones a Goal
        # falls back to workflows that have already exited, and the campaign
        # cannot notice a good surrogate until one finishes.
        live = [
            value
            for report in (kwargs.get("live_reports") or {}).values()
            if isinstance(value := (getattr(report, "metrics", None) or {}).get("best_mse"), float)
        ]
        seen = live + list(self.best_mse.values())
        if seen:
            obs["mse"] = min(seen)
        if self.best_mse:
            obs["best_mse"] = min(self.best_mse.values())
            obs["best_mse_by_type"] = dict(self.best_mse)
        obs["converged"] = len(self.converged)
        return obs

    def on_complete(self, result: WorkflowResult) -> None:
        super().on_complete(result)
        if result.returncode == 0:
            self.succeeded += 1  # a cancelled learner has not met anything

        metrics = result.final_metrics or {}
        self.records.append(
            {
                "workflow_id": result.workflow_id,
                "workflow_type": result.workflow_type,
                "returncode": result.returncode,
                "wall_time_s": result.wall_time_s,
                "spent": dict(result.spent or {}),
                "best_mse": metrics.get("best_mse"),
                "iterations": metrics.get("iteration", metrics.get("iterations")),
                "best_algorithm": metrics.get("best_algorithm"),
            }
        )

        mse = metrics.get("best_mse")
        if isinstance(mse, (int, float)):
            previous = self.best_mse.get(result.workflow_type)
            if previous is None or mse < previous:
                self.best_mse[result.workflow_type] = float(mse)
            # Regardless of returncode: a learner cancelled after crossing
            # the threshold did converge, so this can exceed `succeeded`.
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
            "succeeded": self.succeeded,
            "completed": dict(self.completed),
            "cancelled": dict(self.cancelled),
            "failed": dict(self.failed),
            "converged": len(self.converged),
            "best_mse_by_type": dict(self.best_mse),
            "best_mse": min(self.best_mse.values()) if self.best_mse else None,
        }
