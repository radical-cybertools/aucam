"""Campaign controller for the ROSE campaign: goals, rules, observation.

One controller serves all three campaigns.  `mode` sets two things that sound
like one — the launch rules (a LaunchRule per type, which keeps requesting
learners so there is always more work than capacity) and the goal (a surrogate
under `rose.mse_threshold`, which ends the campaign):

* ``"goals"``  — both: request learners until the science is good enough.
* ``"none"``   — neither: a single batch, ending when it has finished.
* ``"budget"`` — launch rules only: nothing stops it but the allocation.

``cancel`` adds the peer-relative rule below, ``stall_cancel`` AuCaM's
CostCancelRule.  The scheduling policy belongs to the spec, not here.

workflows.py emits ``metrics["mse"]`` (lower is better) alongside a
higher-is-better ``score``, so goals read ``mse`` with
``direction="minimize"`` and the cancel rules read the score.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from src.aucam import (
    CampaignController,
    CampaignDecision,
    CostCancelRule,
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
    where the surrogate landed instead — 0.0 at the goal threshold, 1.0 at the
    noise floor, log-spaced between, and 0.0 for a cancelled or failed run.
    """
    span = math.log10(cfg.rose.mse_threshold / cfg.rose.criterion_threshold)

    def reward(result: WorkflowResult) -> float:
        if result.returncode != 0:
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
        cancel: bool = False,
        stall_cancel: bool = False,
        only: tuple[str, ...] = TYPES,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.cfg = cfg
        self.mode = mode
        self.use_goals = mode == "goals"
        self.use_peer_cancel = cancel
        self.only = only

        rules: list[Any] = [] if mode == "none" else [LaunchRule(t) for t in only]
        if stall_cancel:
            # Stop a learner spending without improving; score is -log10(mse).
            rules += [
                CostCancelRule(
                    workflow_type=t,
                    max_without_improvement=dict(cfg.controller.cancel_without_improvement),
                    direction="maximize",
                    min_delta=cfg.controller.cancel_min_delta,
                )
                for t in only
            ]
        super().__init__(rules=rules)

        # Peer-relative state: what learners reached by each iteration, and
        # which (workflow, iteration) pairs are already counted.
        self.by_iteration: dict[int, list[float]] = {}
        self._counted: set[tuple[str, int]] = set()
        self.peer_cancelled: list[str] = []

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

    # ── peer-relative cancellation ───────────────────────────────────────────

    def decide(self, obs: dict) -> Any:
        """The base rules, plus cancelling learners that are falling behind.

        A `CostCancelRule` asks whether a learner has stopped improving, which
        is the wrong question here: the learners that waste the allocation
        improve steadily, just too slowly to reach the threshold.  This
        compares a learner against the best any peer reached by the same
        iteration, so nothing about the learning curve is hard-coded.
        """
        result = super().decide(obs)
        if not self.use_peer_cancel:
            return result

        reports = obs.get("live_reports") or {}
        self._note_peers(reports)
        for wf_id, why in self._falling_behind(reports).items():
            result.decisions[wf_id] = CampaignDecision.CANCEL
            self.peer_cancelled.append(wf_id)
            logger.info("[ROSE] peer rule: cancelling %s — %s", wf_id, why)
        return result

    @staticmethod
    def _progress(report: Any) -> tuple[int, float] | None:
        """A report's (iteration, best MSE so far), or None if it has neither."""
        metrics = getattr(report, "metrics", None) or {}
        mse = metrics.get("best_mse")
        try:
            value = float(mse)
        except (TypeError, ValueError):
            return None
        if value != value or value <= 0:
            return None
        return int(getattr(report, "iteration", 0) or 0), value

    def _note_peers(self, reports: dict) -> None:
        """Record where each learner had got to, once per iteration."""
        for wf_id, report in reports.items():
            progress = self._progress(report)
            if progress is None:
                continue
            iteration, mse = progress
            key = (wf_id, iteration)
            if key in self._counted:
                continue  # the policy cycles far faster than a learner iterates
            self._counted.add(key)
            self.by_iteration.setdefault(iteration, []).append(mse)

    def _falling_behind(self, reports: dict) -> dict[str, str]:
        """Which running learners are far enough behind their peers to stop."""
        factor = self.cfg.controller.peer_factor
        minimum = self.cfg.controller.peer_min
        bar = self.cfg.rose.mse_threshold
        out: dict[str, str] = {}

        for wf_id, report in reports.items():
            progress = self._progress(report)
            if progress is None:
                continue  # never cancel a workflow for staying silent
            iteration, mse = progress
            if mse <= bar:
                continue  # already delivered what the campaign asked for
            peers = self.by_iteration.get(iteration) or []
            if len(peers) < minimum:
                continue  # not enough of a field to judge against yet
            # The best, not the median: most learners are whichever type is
            # cheapest to launch, so the median *is* the slow type.
            par = min(peers)
            if mse > factor * par:
                out[wf_id] = (
                    f"mse {mse:.2g} at iteration {iteration}, against {par:.2g} "
                    f"from the best of {len(peers)} learners there"
                )
        return out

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
        obs["peer_cancelled"] = len(self.peer_cancelled)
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
            "peer_cancelled": len(self.peer_cancelled),
            "best_mse_by_type": dict(self.best_mse),
            "best_mse": min(self.best_mse.values()) if self.best_mse else None,
        }
