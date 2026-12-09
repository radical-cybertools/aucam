"""Campaign controllers: the AuCaM campaign, and the bookkeeping the baselines share.

**The campaign** (``MultiTargetController``) has to deliver a validated
surrogate for every target, on one shared allocation.  Each cycle it:

1. **Cancels learners that are behind** — a learner whose best MSE is
   ``dominance_factor`` times worse than another learner on its target had
   reached by the same iteration, once both are past ``probe_iterations`` —
   and, through a ``CostCancelRule`` per target, learners that keep spending
   without improving.  ROSE's own criterion only ever fires on success, so on
   its own a learner that is never going to get there runs to ``max_iter``.
2. **Holds a target while a surrogate is validated.**  A learner that meets
   ROSE's criterion releases a validation workflow (``WorkflowDependency``);
   the target's other learners are PAUSED meanwhile, then CANCELLED if the
   surrogate passes (the target's goal is met and its queue is cleared) or
   RESUMED if it fails.
3. **Starts learners where they are needed**, with the strategy that is
   doing best on that target so far and **warm-started from the most
   advanced learner's data**, so the simulations a cancelled or failed
   learner paid for are kept — when a target has nothing running, or a
   surrogate failed validation.  A target that is done needs nothing more,
   so the capacity it used goes to the targets still open.

The campaign ends when every target's goal — a validated surrogate under its
bar — is met (one ``Goal`` per target), or when the allocation runs out.

**The baselines** (``BaselineController``) run one ROSE learner group per
target and only keep records: ROSE makes every decision.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

from workflows import labelled

from aucam import (
    CampaignController,
    CampaignDecision,
    CostCancelRule,
    Goal,
    LaunchPriority,
    LaunchRequest,
    PolicyResult,
    WorkflowResult,
)

logger = logging.getLogger(__name__)

#: The modes: AuCaM steering, and the two ROSE baselines.
MODES = ("campaign", "selector", "parallel")


def learn_type(target: str) -> str:
    return f"learn_{target}"


def validate_type(target: str) -> str:
    return f"validate_{target}"


def _target_of(workflow_type: str) -> str:
    return workflow_type.split("_", 1)[1]


@dataclass
class _Learner:
    """What the controller knows about one learner, live or finished."""

    wf_id: str
    target: str
    strategy: str
    # best MSE so far after each iteration (index 0 = iteration 1)
    curve: list[float] = field(default_factory=list)
    workdir: str | None = None
    done: bool = False

    @property
    def best(self) -> float:
        return self.curve[-1] if self.curve else math.inf

    def best_by(self, iteration: int) -> float:
        """Best MSE it had reached by `iteration` (1-based)."""
        if not self.curve:
            return math.inf
        return self.curve[min(iteration, len(self.curve)) - 1]


@dataclass
class _Target:
    name: str
    threshold: float
    status: str = "open"  # open | validating | done
    validating: list[str] = field(default_factory=list)  # learner ids awaiting validation
    paused: set[str] = field(default_factory=set)
    relaunches: int = 0
    val_mse: float | None = None


class _Records:
    """Per-workflow records for the results file, shared by every mode."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def record(self, result: WorkflowResult) -> dict:
        m = result.final_metrics or {}
        rec = {
            "workflow_id": result.workflow_id,
            "workflow_type": result.workflow_type,
            "target": m.get("target") or _target_of(result.workflow_type),
            "strategy": m.get("strategy"),
            "returncode": result.returncode,
            "reason": result.reason,
            "wall_time_s": result.wall_time_s,
            "spent": dict(result.spent or {}),
            "best_mse": m.get("best_mse"),
            "val_mse": m.get("val_mse"),
            "iterations": m.get("iteration"),
            "new_labels": m.get("new_labels"),
            "warm_start": m.get("warm_start"),
        }
        self.records.append(rec)
        return rec


class MultiTargetController(CampaignController):
    """AuCaM's campaign: every target validated, on one shared allocation."""

    def __init__(self, cfg: Any, *, order: list[str] | None = None) -> None:
        c = cfg.controller
        rules = [
            CostCancelRule(
                learn_type(t.name),
                max_without_improvement={"cpu_hours": c.stall_cpu_hours},
                direction="maximize",  # the score is -log10(mse)
                min_delta=c.stall_min_delta,
            )
            for t in cfg.targets
        ]
        super().__init__(rules=rules)
        self.cfg = cfg
        self.targets = {t.name: _Target(t.name, t.mse_threshold) for t in cfg.targets}
        self.learners: dict[str, _Learner] = {}
        self._started = False
        self._order = order or [t.name for t in cfg.targets]
        self._log = _Records()
        self.events: list[dict] = []  # what the controller decided, and why
        self._pending: list[Any] = []  # requests decided in on_complete()
        self._warm: dict[str, str] = {}  # learner id → the directory it started from
        self._continued: dict[str, set[str]] = {}  # data directory → strategies continued from it
        self._stalled: set[str] = set()  # learners cancelled for not improving

    @property
    def records(self) -> list[dict]:
        return self._log.records

    # ── goals ────────────────────────────────────────────────────────────────

    def goals(self) -> list[Goal]:
        """One per target: a surrogate that passed validation under its bar."""
        return [
            Goal(
                name=t.name,
                # Its own metric name per target: AuCaM's "no data for this
                # goal" check is kept per metric, so goals sharing one name
                # would warn about each other every cycle.
                metric=f"val_mse_{t.name}",
                threshold=t.mse_threshold,
                direction="minimize",
                source="recorded",
                workflows=(validate_type(t.name),),
            )
            for t in self.cfg.targets
        ]

    # ── launching ────────────────────────────────────────────────────────────

    def _request(self, target: str, strategy: str, *, warm: str | None = None, why: str) -> Any:
        self.events.append(
            {
                "event": "launch",
                "target": target,
                "strategy": strategy,
                "warm_start": warm,
                "why": why,
            }
        )
        logger.info(
            "[CAMPAIGN] launch %s/%s%s — %s", target, strategy, " (warm start)" if warm else "", why
        )
        return LaunchRequest.make(
            learn_type(target),
            LaunchPriority.HIGH if warm else LaunchPriority.NORMAL,
            context={"strategy": strategy, "warm_start": warm},
            requester="campaign",
        )

    def _first_round(self) -> list[Any]:
        """One learner per (target, strategy), a target's learners together.

        The capacity holds fewer than all of them, so the last target waits,
        exactly as it does in the baselines, which get the same target order.
        Starting a target's learners together is what lets them be compared
        at the same iteration; the waiting target starts as soon as
        cancelled learners free their cpus, not when a whole target is done.
        """
        return [
            self._request(t, s, why="first round")
            for t in self._order
            for s in self.cfg.rose.strategies
        ]

    def _best_on(self, target: str) -> _Learner | None:
        """The learner with the lowest MSE on `target` so far, running or not."""
        mine = [lr for lr in self.learners.values() if lr.target == target and lr.curve]
        return min(mine, key=lambda lr: lr.best, default=None)

    def _ranking(self, target: str) -> list[str]:
        """Strategies by the best MSE any of their learners reached on `target`."""
        best: dict[str, float] = {}
        for lr in self.learners.values():
            if lr.target == target and lr.curve:
                best[lr.strategy] = min(best.get(lr.strategy, math.inf), lr.best)
        return sorted(self.cfg.rose.strategies, key=lambda s: best.get(s, math.inf))

    def _relaunch(self, target: str, why: str, source: _Learner | None = None) -> list[Any]:
        """Continue `target` from its most advanced data.

        With the strategy doing best on the target — unless that strategy
        has already been continued from this very data, which means it got
        stuck there: then the next one in the ranking.  A strategy that
        stalls usually has a blind spot (``uncertainty`` keeps sampling where
        its neighbours disagree and never looks at a gap), and another one
        working on the same data covers it.
        """
        st = self.targets[target]
        if st.relaunches >= self.cfg.controller.max_relaunches:
            return []
        lead = source or self._best_on(target)
        if lead is None or lead.workdir is None:
            return []
        tried = self._continued.setdefault(lead.workdir, set())
        ranking = [s for s in self._ranking(target) if s not in tried]
        if lead.strategy not in tried and lead.wf_id not in self._stalled:
            strategy = lead.strategy
        else:
            others = [s for s in ranking if s != lead.strategy]
            strategy = (others or ranking or [lead.strategy])[0]
        tried.add(strategy)
        st.relaunches += 1
        return [self._request(target, strategy, warm=lead.workdir, why=why)]

    # ── the policy cycle ─────────────────────────────────────────────────────

    def decide(self, obs: dict) -> PolicyResult:
        live = obs.get("live_reports") or {}
        wf_types: dict[str, str] = obs.get("wf_types") or {}
        q = obs["queue_snapshot"]

        self._track(live, wf_types)
        # CostCancelRule: learners spending without improving.  Not the ones
        # held while their target is validated: holding is not stalling.
        held = set().union(*(t.paused for t in self.targets.values()))
        result = self._apply_rules(
            self._rules, {**obs, "wf_types": {w: t for w, t in wf_types.items() if w not in held}}
        )
        decisions, reasons = result.decisions, result.reasons
        for wf_id in decisions:
            reasons.setdefault(wf_id, "stalled: spending without improving")
            self._stalled.add(wf_id)
        requests: list[Any] = [] if self._started else self._first_round()
        self._started = True
        requests += self._pending
        self._pending = []
        pending = {r.workflow_type for r in requests}
        cancel_queued: dict[str, int] = {}

        running = {
            wf_id: self.learners[wf_id]
            for wf_id, wt in wf_types.items()
            if wt.startswith("learn_") and wf_id in self.learners
        }
        launched = {w for w, wt in wf_types.items() if wt.startswith("learn_")}
        for name, st in self.targets.items():
            mine = {w: lr for w, lr in running.items() if lr.target == name}
            # Running at all, reported yet or not.
            on_target = {w for w in launched if wf_types[w] == learn_type(name)}
            if st.status == "done":
                for wf_id in on_target:
                    decisions[wf_id] = CampaignDecision.CANCEL
                    reasons[wf_id] = f"{name} delivered"
                if q.by_type.get(learn_type(name)):
                    cancel_queued[learn_type(name)] = q.by_type[learn_type(name)]
                continue
            if st.status == "validating":
                for wf_id in mine:
                    if wf_id not in st.paused and wf_id not in decisions:
                        decisions[wf_id] = CampaignDecision.PAUSE
                        st.paused.add(wf_id)
                continue
            # open
            for wf_id in list(st.paused):
                if wf_id in mine and wf_id not in decisions:
                    decisions[wf_id] = CampaignDecision.RESUME
            st.paused.clear()
            self._cancel_dominated(mine, decisions, reasons)
            alive = [w for w in on_target if decisions.get(w) is not CampaignDecision.CANCEL]
            if (
                not alive
                and not q.by_type.get(learn_type(name))
                and learn_type(name) not in pending
            ):
                requests += self._relaunch(name, "nothing left running on this target")

        return PolicyResult(
            decisions=decisions,
            launch_requests=requests,
            cancel_queued=cancel_queued or None,
            reasons=reasons,
        )

    def _track(self, live: dict, wf_types: dict) -> None:
        for wf_id, report in live.items():
            wt = wf_types.get(wf_id, "")
            if not wt.startswith("learn_"):
                continue
            m = getattr(report, "metrics", None) or {}
            lr = self.learners.get(wf_id)
            if lr is None:
                lr = self.learners[wf_id] = _Learner(
                    wf_id, _target_of(wt), m.get("strategy") or "?"
                )
            if m.get("warm_start"):
                self._warm.setdefault(wf_id, m["warm_start"])
            it, best = m.get("iteration"), m.get("best_mse")
            if isinstance(it, int) and isinstance(best, float) and it > len(lr.curve):
                lr.curve.extend([best] * (it - len(lr.curve)))
            if m.get("workdir"):
                lr.workdir = m["workdir"]
            if lr.workdir is None:
                lr.workdir = str(self.cfg.rose.workdir(wf_id))

    def _cancel_dominated(self, mine: dict, decisions: dict, reasons: dict) -> None:
        """Cancel learners clearly behind another learner on the same target."""
        c = self.cfg.controller
        for wf_id, lr in mine.items():
            n = len(lr.curve)
            if n < c.probe_iterations or wf_id in decisions:
                continue
            others = [
                o
                for o in self.learners.values()
                if o.target == lr.target and o.wf_id != wf_id and len(o.curve) >= c.probe_iterations
            ]
            if not others:
                continue
            ref = min(others, key=lambda o: o.best_by(n))
            if lr.best > c.dominance_factor * ref.best_by(n):
                # Keep at least one learner on the target running.
                alive = [
                    w
                    for w in mine
                    if w != wf_id and decisions.get(w) is not CampaignDecision.CANCEL
                ]
                if not alive and ref.done:
                    continue
                decisions[wf_id] = CampaignDecision.CANCEL
                reasons[wf_id] = (
                    f"behind: best mse {lr.best:.2e} after {n} iterations, "
                    f"{ref.strategy} had {ref.best_by(n):.2e}"
                )
                self.events.append(
                    {
                        "event": "cancel",
                        "target": lr.target,
                        "strategy": lr.strategy,
                        "why": reasons[wf_id],
                    }
                )

    # ── completions ──────────────────────────────────────────────────────────

    def on_complete(self, result: WorkflowResult) -> None:
        super().on_complete(result)
        rec = self._log.record(result)
        wt = result.workflow_type
        target = self.targets.get(rec["target"])
        if target is None:
            return

        if wt.startswith("learn_"):
            m = result.final_metrics or {}
            # Simulations it ran, counted from its directory: a learner
            # AuCaM cancels never sends its final report.
            own = self.cfg.rose.workdir(result.workflow_id)
            warm = self._warm.pop(result.workflow_id, None)
            rec["warm_start"] = warm
            rec["new_labels"] = max(0, labelled(own) - (labelled(warm) if warm else 0))
            lr = self.learners.get(result.workflow_id) or _Learner(
                result.workflow_id, target.name, m.get("strategy") or "?"
            )
            self.learners[result.workflow_id] = lr
            lr.done = True
            lr.workdir = m.get("workdir") or str(self.cfg.rose.workdir(result.workflow_id))
            best = m.get("best_mse")
            if isinstance(best, float) and best < lr.best:
                lr.curve.append(best)
            if converged(result, target.threshold) and target.status != "done":
                # The DAG launches its validation; hold the target meanwhile.
                target.status = "validating"
                target.validating.append(result.workflow_id)
                logger.info(
                    "[CAMPAIGN] %s: %s converged (%.2e) — validating",
                    target.name,
                    result.workflow_id,
                    best,
                )

        elif wt.startswith("validate_"):
            m = result.final_metrics or {}
            val, source = m.get("val_mse"), m.get("source")
            if source in target.validating:
                target.validating.remove(source)
            passed = isinstance(val, float) and val <= target.threshold
            self.events.append(
                {"event": "validation", "target": target.name, "val_mse": val, "passed": passed}
            )
            if passed:
                target.status, target.val_mse = "done", val
                logger.info("[CAMPAIGN] %s delivered: validated mse %.2e", target.name, val)
            elif target.status == "validating" and not target.validating:
                target.status = "open"
                logger.info(
                    "[CAMPAIGN] %s: validation FAILED (%.2e > %.2e) — resuming",
                    target.name,
                    val or math.nan,
                    target.threshold,
                )
                # Keep learning from the surrogate that nearly made it.
                lead = self.learners.get(source)
                self._pending.extend(self._relaunch(target.name, "validation failed", lead))

    def get_summary(self) -> dict:
        return {
            "delivered": {n: t.status == "done" for n, t in self.targets.items()},
            "val_mse": {n: t.val_mse for n, t in self.targets.items()},
            "relaunches": {n: t.relaunches for n, t in self.targets.items()},
            "completed": dict(self.completed),
            "cancelled": dict(self.cancelled),
            "failed": dict(self.failed),
        }


def converged(result: WorkflowResult, threshold: float) -> bool:
    """A learner that finished with ROSE's criterion met: what releases validation."""
    best = (result.final_metrics or {}).get("best_mse")
    return result.returncode == 0 and isinstance(best, (int, float)) and best <= threshold


class BaselineController(CampaignController):
    """The baselines: ROSE decides everything; this only keeps records."""

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg
        self._log = _Records()

    @property
    def records(self) -> list[dict]:
        return self._log.records

    def on_complete(self, result: WorkflowResult) -> None:
        super().on_complete(result)
        self._log.record(result)

    def get_summary(self) -> dict:
        delivered, val = {}, {}
        for r in self.records:
            t = self.cfg.target(r["target"])
            v = r["val_mse"]
            val[t.name] = v
            delivered[t.name] = isinstance(v, float) and v <= t.mse_threshold
        return {
            "delivered": delivered,
            "val_mse": val,
            "completed": dict(self.completed),
            "cancelled": dict(self.cancelled),
            "failed": dict(self.failed),
        }
