"""The AuCaM campaign's controller.

The campaign must deliver a validated surrogate for every target, as soon as
possible, on one fixed capacity.  It runs one learner per (target, strategy)
in **slices**: a short ROSE run of a few iterations, after which the learner
ends and reports, and its next slice continues from its data.  A target's
learners run their slices together, in **rounds**: the next round starts
when all of them have finished, so the target's cpus are shared out at once
and none sit idle.  A slice's cpus set its batch (``batch_per_cpu``): more
cpus, more simulations per iteration.  Each open target's share is the
capacity over the targets still open, so a delivered target's cpus go to
the others.  Between rounds AuCaM
decides how big each slice is and who stops, by one of three policies
(``controller.policy``):

* ``controller`` — every learner on a target gets an equal part of its
  share, and **the controller kills** the learners that will never reach
  the bar.  It fits a power law with a floor to each learner's curve (best
  error against points labelled); once a learner has ``kill_after`` points,
  over a ``kill_span``-fold growth of its data, and the fitted floor is above
  ``kill_margin`` × the bar, it is killed.  Never the last learner on a
  target: killing cannot be undone, so it waits for that evidence.
* ``bandit`` — **the bandit sizes the slices** (``RankedBanditPolicy``,
  ranked_bandit.py).  After a round at equal parts, every learner keeps
  running, and the bandit splits the target's share by its ranking of them:
  each (target, strategy) is an arm, rewarded by the share of the way to its
  bar a slice covered per simulation (``slice_reward``).  Nothing is killed.
* ``both`` — the bandit sizes, and the controller kills.

**Converged, on the trend.**  A slice stops as converged when its reading is
under its threshold *and* so is its fitted curve (workflows.py), not on one
noisy reading.  That releases a validation of its surrogate on fresh data
(``WorkflowDependency``).  If it passes, the target's goal is met: its
learners are cancelled and its queued slices dropped.  If it fails, that
learner continues with a stricter threshold.

The campaign ends when every target's goal — a validated surrogate under its
bar, one ``Goal`` per target — is met.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Any

from workflows import labelled

from aucam import (
    CampaignController,
    CampaignDecision,
    Goal,
    LaunchRequest,
    PolicyResult,
    WorkflowResult,
)

logger = logging.getLogger(__name__)

#: How the campaign shares out the cpus (see the module docstring).
POLICIES = ("controller", "bandit", "both")


def arm_type(target: str, strategy: str) -> str:
    """The workflow type of one learner: one bandit arm."""
    return f"learn_{target}_{strategy}"


def validate_type(target: str) -> str:
    return f"validate_{target}"


def converged(result: WorkflowResult) -> bool:
    """A slice that ended converged (its reading and its trend under its
    threshold, workflows.py): what releases a validation."""
    m = result.final_metrics or {}
    return result.returncode == 0 and bool(m.get("criterion_met"))


def slice_reward(scale: float, bars: dict[str, float]):
    """The bandit's reward for one finished workflow, in [0, 1].

    For a learner's slice: the share of the way to its target's bar it
    covered, ``log(before / after) / log(before / bar)``, per 100
    simulations it ran, as ``1 - exp(-rate / scale)``.  Per simulation, so a
    learner's score does not depend on the cpus it was given; against the
    distance to the bar, so a hard target's learners are not outscored for
    being hard.  A cancelled slice still counts what it did.  Validations
    score 1, so they run as soon as they can.
    """

    def reward(result: WorkflowResult) -> float:
        if result.workflow_type.startswith("validate_"):
            return 1.0
        m = result.final_metrics or {}
        before, after = m.get("mse_before") or m.get("first_mse"), m.get("best_mse")
        bar = bars.get(m.get("target") or "")
        sims = m.get("new_labels") or 0
        if not (isinstance(before, float) and isinstance(after, float) and bar) or sims <= 0:
            return 0.0
        if after <= 0 or before <= bar:
            return 1.0 if after <= bar else 0.0
        covered = min(1.0, max(0.0, math.log(before / after) / math.log(before / bar)))
        return 1.0 - math.exp(-(100.0 * covered / sims) / scale)

    return reward


@dataclass
class _Arm:
    """One learner: a target and a strategy, across its slices."""

    target: str
    strategy: str
    data: str | None = None  # the directory its next slice continues from
    history: list = field(default_factory=list)  # [(points labelled, best mse)] per iteration
    best: float = math.inf
    iterations: int = 0
    slices: int = 0
    busy: bool = False  # a slice queued or running
    killed: bool = False
    criterion: float | None = None  # its threshold, if stricter than the bar
    validating: bool = False  # its surrogate is being validated: wait for the verdict


@dataclass
class _Target:
    name: str
    threshold: float
    done: bool = False
    val_mse: float | None = None


class _Records:
    """Per-workflow records for the results file."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def record(self, result: WorkflowResult, **extra: Any) -> dict:
        m = result.final_metrics or {}
        rec = {
            "workflow_id": result.workflow_id,
            "workflow_type": result.workflow_type,
            "target": m.get("target"),
            "strategy": m.get("strategy"),
            "returncode": result.returncode,
            "reason": result.reason,
            "wall_time_s": result.wall_time_s,
            "spent": dict(result.spent or {}),
            "resources": dict(result.resources or {}),
            "best_mse": m.get("best_mse"),
            "val_mse": m.get("val_mse"),
            "iterations": m.get("iteration"),
            "new_labels": m.get("new_labels"),
            **extra,
        }
        self.records.append(rec)
        return rec


class SliceController(CampaignController):
    """AuCaM's campaign: every target validated, as soon as possible."""

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg
        self.targets = {t.name: _Target(t.name, t.mse_threshold) for t in cfg.targets}
        self.arms = {
            arm_type(t.name, s): _Arm(t.name, s) for t in cfg.targets for s in cfg.rose.strategies
        }
        self._log = _Records()
        self.events: list[dict] = []  # what the controller decided, and why

    @property
    def records(self) -> list[dict]:
        return self._log.records

    def goals(self) -> list[Goal]:
        """One per target: a surrogate that passed validation under its bar."""
        return [
            Goal(
                name=t.name,
                # Its own metric name per target: AuCaM's "no data for this
                # goal" check is kept per metric.
                metric=f"val_mse_{t.name}",
                threshold=t.mse_threshold,
                direction="minimize",
                source="recorded",
                workflows=(validate_type(t.name),),
            )
            for t in self.cfg.targets
        ]

    # ── the policy cycle ─────────────────────────────────────────────────────

    def _share(self) -> float:
        """Cpus per open target: the capacity over the targets still open.
        Nothing is held back for validations: one starts only when a slice
        converges, and that slice's cpus are free by then."""
        capacity = float(self.cfg.budget.capacity.get("cpus", 1))
        return capacity / max(1, sum(not t.done for t in self.targets.values()))

    def _cpus(self, live: list[_Arm]) -> float:
        """Cpus for a slice of one of `live` (the learners on its target): an
        equal part of the target's share.  For the bandit's sized slices this
        is the starting point; RankedBanditPolicy sizes them."""
        return math.floor(self._share() / len(live) * 100) / 100  # down: the parts fit

    def _ranked(self) -> bool:
        """Whether the bandit sizes the slices (RankedBanditPolicy)."""
        return self.cfg.controller.policy in ("bandit", "both")

    def _kill(
        self, st: _Target, live: list[_Arm], decisions: dict, reasons: dict, wf_types: dict
    ) -> None:
        """Kill the learners on `st` that will never reach its bar: once a
        learner has ``kill_after`` points on its curve, spanning a
        ``kill_span``-fold growth of its data, fit the floor the curve is
        levelling off at (``projected_floor``) and kill it if that is above
        ``kill_margin`` × the bar.  Never the last learner on a target.

        The span matters when the bandit sizes: a learner on a sliver of cpus
        gathers its points over little data, and a floor fitted to a short
        stretch of curve is a guess.

        Only the hopeless: killing cannot be undone, so it waits for that
        evidence, and a learner merely behind its rivals is left to the
        bandit, whose choices can.
        """
        from workflows import projected_floor  # noqa: PLC0415

        c = self.cfg.controller
        if c.policy == "bandit":
            return
        for a in list(live):
            alive = [o for o in live if not o.killed]
            if len(alive) < 2 or len(a.history) < c.kill_after:
                continue
            if a.history[-1][0] < c.kill_span * a.history[0][0]:
                continue
            floor = projected_floor([tuple(h) for h in a.history])
            if floor is None or floor <= c.kill_margin * st.threshold:
                continue
            a.killed = True
            why = f"levels off at ~{floor:.2e}, above the bar {st.threshold:.2e}"
            t = arm_type(a.target, a.strategy)
            for wf_id, wt in wf_types.items():
                if wt == t:
                    decisions[wf_id] = CampaignDecision.CANCEL
                    reasons[wf_id] = why
            self.events.append(
                {"event": "kill", "target": a.target, "strategy": a.strategy, "why": why}
            )
            logger.info("[CAMPAIGN] %s/%s killed — %s", a.target, a.strategy, why)

    def _slice(self, arm: _Arm) -> int:
        lengths = self.cfg.controller.slice_iterations
        return lengths[min(arm.slices, len(lengths) - 1)]

    def decide(self, obs: dict) -> PolicyResult:
        wf_types: dict[str, str] = obs.get("wf_types") or {}
        q = obs["queue_snapshot"]
        decisions: dict[str, CampaignDecision] = {}
        reasons: dict[str, str] = {}
        requests: list[Any] = []
        cancel_queued: dict[str, int] = {}

        # What the learners report mid-slice: their best-so-far curve.
        for wf_id, report in (obs.get("live_reports") or {}).items():
            a = self.arms.get(wf_types.get(wf_id, ""))
            h = (getattr(report, "metrics", None) or {}).get("history")
            if a is not None and h and len(h) > len(a.history):
                a.history = [tuple(x) for x in h]
                a.best = min(a.best, a.history[-1][1])

        for name, st in self.targets.items():
            mine = [a for t, a in self.arms.items() if a.target == name]
            if st.done:
                for wf_id, wt in wf_types.items():
                    if wt in self.arms and self.arms[wt].target == name:
                        decisions[wf_id] = CampaignDecision.CANCEL
                        reasons[wf_id] = f"{name} delivered"
                for a in mine:
                    t = arm_type(a.target, a.strategy)
                    if q.by_type.get(t):
                        cancel_queued[t] = q.by_type[t]
                continue
            running_types = set(wf_types.values())
            for a in mine:
                t = arm_type(a.target, a.strategy)
                if a.killed:
                    # Killed: free its cpus now, not when its slice ends.
                    for wf_id, wt in wf_types.items():
                        if wt == t:
                            decisions[wf_id] = CampaignDecision.CANCEL
                            reasons[wf_id] = "killed"
                    if q.by_type.get(t):
                        cancel_queued[t] = q.by_type[t]
                elif not a.busy and (t in running_types or q.by_type.get(t)):
                    # A slice of it is already queued or running that this
                    # controller did not ask for in this run — after a
                    # restart, AuCaM queues the checkpoint's again: adopt it.
                    a.busy = True
                elif a.busy and t not in running_types and not q.by_type.get(t):
                    # Its request was dropped by AuCaM (e.g. it no longer fit
                    # the budget): free the learner to ask again.
                    a.busy = False
            validation = validate_type(name)
            if validation not in running_types and not q.by_type.get(validation):
                # No verdict is coming: a validation that crashed reports no
                # source to say whose it was, and one that did not fit the
                # budget never ran.  The learner goes on and converges again.
                for a in mine:
                    if a.validating:
                        a.validating = False
                        logger.warning(
                            "[CAMPAIGN] %s/%s: its validation ended without a verdict — going on",
                            a.target,
                            a.strategy,
                        )
            live = [a for a in mine if not a.killed]
            self._kill(st, live, decisions, reasons, wf_types)
            live = [a for a in live if not a.killed]
            if any(a.busy or a.validating for a in live):
                continue  # its round is still running: the next waits for all
            # A new round: every live learner on the target, together, its
            # share split between them at once.
            group = [arm_type(o.target, o.strategy) for o in live]
            ranked = self._ranked()
            for a in live:
                cpus = self._cpus(live)
                n = self._slice(a)
                a.busy = True
                context = {
                    "iterations": n,
                    "warm_start": a.data,
                    "criterion": a.criterion,
                    "mse_before": a.best if math.isfinite(a.best) else None,
                    "history": a.history,
                }
                if ranked:
                    # The bandit sizes it: its target's share, split between
                    # these learners by rank (ranked_bandit.py).
                    context["rank_among"] = group
                    context["share"] = round(self._share(), 2)
                requests.append(
                    LaunchRequest.make(
                        arm_type(a.target, a.strategy),
                        context=context,
                        resources={"cpus": cpus},
                        # Its own limit, sized to this slice (the bandit scales
                        # it with the cpus it gives): the one AuCaM would learn
                        # for the type comes from past slices of any size.
                        # exact: otherwise it is a floor, which AuCaM raises to
                        # that learned one.
                        exact=True,
                        spending_limit={
                            "cpu_hours": round(
                                cpus * n * self.cfg.controller.seconds_per_iteration / 3600, 4
                            )
                        },
                    )
                )
                self.events.append(
                    {
                        "event": "slice",
                        "target": a.target,
                        "strategy": a.strategy,
                        "cpus": "ranked" if ranked else cpus,
                        "iterations": n,
                        "slice": a.slices + 1,
                        "best_before": a.best if math.isfinite(a.best) else None,
                    }
                )
                logger.info(
                    "[CAMPAIGN] %s/%s: slice %s, %s iterations on %s (best so far %s)",
                    a.target,
                    a.strategy,
                    a.slices + 1,
                    n,
                    "cpus by rank" if ranked else f"{cpus} cpus",
                    f"{a.best:.2e}" if math.isfinite(a.best) else "-",
                )

        # Round robin across targets, so no target's requests all queue
        # behind another's.
        by_target: dict[str, list[Any]] = {}
        for r in requests:
            by_target.setdefault(self.arms[r.workflow_type].target, []).append(r)
        lanes = list(by_target.values())
        requests = [
            lane[i]
            for i in range(max(map(len, lanes), default=0))
            for lane in lanes
            if i < len(lane)
        ]
        return PolicyResult(
            decisions=decisions,
            launch_requests=requests,
            cancel_queued=cancel_queued or None,
            reasons=reasons,
        )

    # ── completions ──────────────────────────────────────────────────────────

    def on_complete(self, result: WorkflowResult) -> None:
        super().on_complete(result)
        wt = result.workflow_type
        m = result.final_metrics or {}

        if wt in self.arms:
            a = self.arms[wt]
            st = self.targets[a.target]
            own = self.cfg.rose.workdir(result.workflow_id)
            warm = m.get("warm_start")
            self._log.record(
                result,
                target=a.target,
                strategy=a.strategy,
                new_labels=max(0, labelled(own) - (labelled(warm) if warm else 0)),
                slice=a.slices + 1,
            )
            a.busy = False
            if labelled(own):  # it got far enough to leave data to continue from
                a.data = str(own)
                a.slices += 1
                a.iterations += int(m.get("iteration") or 0)
            best = m.get("best_mse")
            if isinstance(best, float):
                a.best = min(a.best, best)
            if m.get("history") and len(m["history"]) >= len(a.history):
                a.history = [tuple(x) for x in m["history"]]
            if converged(result) and not st.done:
                a.validating = True
                logger.info(
                    "[CAMPAIGN] %s/%s converged (%.2e) — validating", a.target, a.strategy, best
                )

        elif wt.startswith("validate_"):
            self._log.record(result)
            name = wt.split("_", 1)[1]
            st = self.targets[name]
            val = m.get("val_mse")
            source = m.get("source") or ""
            passed = isinstance(val, float) and val <= st.threshold
            owner = None
            for a in self.arms.values():
                if a.target == name and a.data and source and a.data.endswith(source):
                    a.validating = False
                    owner = a.strategy
            self.events.append(
                {
                    "event": "validation",
                    "target": name,
                    "strategy": owner,
                    "val_mse": val,
                    "passed": passed,
                }
            )
            if passed and not st.done:
                st.done, st.val_mse = True, val
                logger.info("[CAMPAIGN] %s delivered: validated mse %.2e", name, val)
            elif not passed:
                # Continue that learner with a stricter threshold, so it keeps
                # learning instead of being sent back on the same pass.
                for a in self.arms.values():
                    if a.target == name and a.data and source and a.data.endswith(source):
                        a.criterion = (a.criterion or st.threshold) * (
                            self.cfg.controller.stricter_after_failed_validation
                        )
                logger.info("[CAMPAIGN] %s: validation failed (%s)", name, val)
        else:
            self._log.record(result)

    # ── checkpoint and restart ──────────────────────────────────────────────

    def state(self) -> dict:
        """What a restarted campaign needs to carry on (saved in AuCaM's
        checkpoint): which targets are delivered, and each learner's data,
        curve and fate."""
        base = super().state()
        return {
            **(base if isinstance(base, dict) else {}),
            "targets": {n: asdict(t) for n, t in self.targets.items()},
            "arms": {k: asdict(a) for k, a in self.arms.items()},
            "events": list(self.events),
        }

    def restore(self, state: Any) -> None:
        """Load what ``state()`` saved.  Nothing is running after a restart,
        so no learner is busy or waiting for a validation: each continues
        from its data on the next cycle."""
        super().restore(state)
        if not isinstance(state, dict):
            return
        for name, saved in (state.get("targets") or {}).items():
            if name in self.targets:
                self.targets[name] = _Target(**saved)
        for key, saved in (state.get("arms") or {}).items():
            if key in self.arms:
                arm = _Arm(**saved)
                arm.history = [tuple(h) for h in arm.history]
                arm.busy = arm.validating = False
                self.arms[key] = arm
        self.events = list(state.get("events") or [])

    def get_summary(self) -> dict:
        return {
            "delivered": {n: t.done for n, t in self.targets.items()},
            "val_mse": {n: t.val_mse for n, t in self.targets.items()},
            "policy": self.cfg.controller.policy,
            "slices": {t: a.slices for t, a in self.arms.items()},
            "killed": [t for t, a in self.arms.items() if a.killed],
            "completed": dict(self.completed),
            "cancelled": dict(self.cancelled),
            "failed": dict(self.failed),
        }
