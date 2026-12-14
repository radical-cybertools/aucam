"""CampaignController base class, Rule primitives, and PolicyResult."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .reporter import WorkflowReport
from .types import CampaignDecision, LaunchRequest, QueueSnapshot, WorkflowResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rule primitives — live in src/aucam so any campaign can reuse them
# ---------------------------------------------------------------------------


@dataclass
class CancelRule:
    """Cancel a running workflow when `when(report)` returns True."""

    workflow_type: str
    when: Callable[[WorkflowReport], bool]


@dataclass
class CostCancelRule:
    """Cancel a running workflow that keeps spending without improving its score.

    A workflow of ``workflow_type`` is cancelled once it has spent
    ``max_without_improvement`` (in any one dimension, e.g.
    ``{"gpu_hours": 5.0}``) since its score last improved, or since it started
    if it has not reported a score yet.  ``direction`` says whether a higher
    ("maximize") or lower ("minimize") score is better; a change smaller than
    ``min_delta`` is not an improvement.

    Spending so far comes from ``obs["wf_spend"]`` (AuCaM fills it each policy
    cycle); the score is checked once per cycle, from the latest report.
    """

    workflow_type: str
    max_without_improvement: dict[str, float]
    direction: str = "maximize"
    min_delta: float = 0.0
    # wf_id -> (best score or None, spending when it was reached)
    _best: dict[str, tuple[float | None, dict[str, float]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.direction not in ("maximize", "minimize"):
            raise ValueError("direction must be 'maximize' or 'minimize'")

    def check(self, wf_id: str, score: float | None, spent: dict[str, float]) -> str | None:
        """Update the workflow's best score; return why to cancel it, or None."""
        best, at_best = self._best.get(wf_id, (None, {}))
        if isinstance(score, (int, float)):
            better = (
                best is None
                or (self.direction == "maximize" and score > best + self.min_delta)
                or (self.direction == "minimize" and score < best - self.min_delta)
            )
            if better:
                self._best[wf_id] = (float(score), dict(spent))
                return None
        self._best.setdefault(wf_id, (best, at_best))
        for key, amount in self.max_without_improvement.items():
            since = spent.get(key, 0.0) - at_best.get(key, 0.0)
            if key in spent and since >= amount:
                return f"{key} {since:.4g} spent since its best score {best}"
        return None

    def forget(self, running: set[str]) -> None:
        """Drop state of workflows that are no longer running."""
        for wf_id in [w for w in self._best if w not in running]:
            del self._best[wf_id]


@dataclass
class LaunchRule:
    """Keep requesting a workflow type while the goal is not yet reached."""

    workflow_type: str


# ---------------------------------------------------------------------------
# Goal
# ---------------------------------------------------------------------------


@dataclass
class Goal:
    """A single campaign goal: satisfied when `metric` crosses `threshold`.

    Where the value comes from is `source`:

    * ``"auto"`` (the default) — the observation's value of `metric` if it has
      a numeric one, else the recorded value, as below.
    * ``"observation"`` — the observation only; the goal is unmet while the
      observation has no numeric value for `metric`.
    * ``"recorded"`` — the recorded value only, ignoring the observation.

    The recorded value is the best (in `direction`) that successful workflows
    reported for `metric`, each counted by its own best over all of its
    reports, not only its last one.  ``metric="score"`` means the report
    score; a workflow metric of that name does not displace it.

    `workflows` names the workflow types that count, or None for all of them.
    `count` is how many successful workflows must each have met `threshold`;
    above 1 it counts only workflows that finished while this goal was in
    force, so a goal added or changed mid-campaign counts from then on, and
    the observation has no part in it (hence not with ``"observation"``).
    """

    name: str
    metric: str
    threshold: float
    direction: str  # "minimize" or "maximize"
    source: str = "auto"  # "auto" | "observation" | "recorded"
    count: int = 1
    workflows: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        # Not validating meant a typo (or "minimise") silently read as
        # "maximize", inverting the goal, because satisfied() treats anything
        # that is not "minimize" as "maximize".
        if self.direction not in ("minimize", "maximize"):
            raise ValueError(
                f"Goal({self.name!r}): direction must be 'minimize' or"
                f" 'maximize', not {self.direction!r}"
            )
        if self.source not in ("auto", "observation", "recorded"):
            raise ValueError(
                f"Goal({self.name!r}): source must be 'auto', 'observation' or"
                f" 'recorded', not {self.source!r}"
            )
        if not isinstance(self.count, int) or isinstance(self.count, bool) or self.count < 1:
            raise ValueError(f"Goal({self.name!r}): count must be an int >= 1")
        if self.count > 1 and self.source == "observation":
            raise ValueError(
                f"Goal({self.name!r}): count > 1 counts workflows, which the"
                " observation says nothing about — use 'auto' or 'recorded'"
            )
        if self.workflows is not None:
            # A checkpoint round trip turns the tuple into a list.
            types = (self.workflows,) if isinstance(self.workflows, str) else self.workflows
            object.__setattr__(self, "workflows", tuple(str(t) for t in types))
            if not self.workflows:
                raise ValueError(f"Goal({self.name!r}): workflows is empty; use None for all")

    def satisfied(self, value: float) -> bool:
        if self.direction == "minimize":
            return value <= self.threshold
        return value >= self.threshold


# ---------------------------------------------------------------------------
# PolicyResult
# ---------------------------------------------------------------------------


@dataclass
class WorkflowMessage:
    """A message from the controller to running workflows (``PolicyResult.messages``).

    to      — a workflow id (one running workflow) or a workflow type (every
              running workflow of that type).
    name    — what the message is about, e.g. ``"model"``.
    payload — JSON-serializable data (numbers, strings, lists, dicts), e.g.
              ``{"path": "/models/v3", "version": 3}``.
    sticky  — only with a workflow type: AuCaM also keeps this as the type's
              latest ``name`` value and gives it to every workflow of the type
              launched later, in ``context["messages"][name]`` (a command-line
              workflow: ``CM_MESSAGES``, a JSON object).

    A workflow reads messages with ``await reporter.messages()`` (a
    command-line one with ``aucam-report messages``).
    """

    to: str
    name: str
    payload: Any = None
    sticky: bool = False

    def __post_init__(self) -> None:
        import json  # noqa: PLC0415

        if not self.to or not isinstance(self.to, str):
            raise ValueError("WorkflowMessage.to must be a workflow id or type")
        if not self.name or not isinstance(self.name, str):
            raise ValueError("WorkflowMessage.name must be a non-empty string")
        try:
            json.dumps(self.payload)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"WorkflowMessage {self.name!r}: payload must be JSON-serializable ({exc})"
            ) from exc


@dataclass
class PolicyResult:
    """The controller's decision for one policy cycle."""

    decisions: dict[str, CampaignDecision] = field(default_factory=dict)
    launch_requests: list[LaunchRequest] = field(default_factory=list)
    terminate: bool = False
    cancel_queued: dict[str, int] | None = None
    goals: list[Goal] = field(default_factory=list)
    remove_goals: list[str] = field(default_factory=list)
    #: Why a workflow in ``decisions`` is being stopped, by workflow id.  It
    #: reaches the log, ``WorkflowResult.reason`` and the campaign summary, so
    #: a run that ended early says why without the controller keeping its own
    #: record.
    reasons: dict[str, str] = field(default_factory=dict)
    # OURS, and last on purpose (CONTRIBUTING.md): a field inserted mid-struct
    # reports `CHANGED field_order` and breaks positional construction.
    # Messages to running workflows (WorkflowMessage), e.g. a new model.
    messages: list[WorkflowMessage] = field(default_factory=list)


# ---------------------------------------------------------------------------
# CampaignController — concrete base class
# ---------------------------------------------------------------------------


class CampaignController:
    """
    Base campaign controller.  Fully functional with no subclassing needed
    for simple campaigns; every method is overridable for science-specific logic.

    Parameters
    ----------
    launch : list[str]
        Workflow types to keep requesting each cycle (until goal is reached).
        The scheduler enforces concurrency caps — the controller just expresses intent.
    goal_type : str | None
        Count successful completions of this workflow type toward the goal.
    goal_n : int | None
        Stop when `goal_n` completions of `goal_type` have been recorded.
    rules : list[CancelRule | LaunchRule] | None
        Declarative rule set applied by `decide()`.  `launch` is a shorthand
        that appends a `LaunchRule` for each named workflow type.

    Public counters (updated by `on_complete`, readable by any caller)
    ------------------------------------------------------------------
    completed : {workflow_type: count}   returncode == 0
    cancelled : {workflow_type: count}   returncode == -1
    failed    : {workflow_type: count}   any other returncode
    """

    def __init__(
        self,
        *,
        launch: list[str] | None = None,
        goal_type: str | None = None,
        goal_n: int | None = None,
        rules: list[CancelRule | CostCancelRule | LaunchRule] | None = None,
    ) -> None:
        self._goal_type = goal_type
        self._goal_n = goal_n

        # Merge explicit rules + launch shorthand into one list
        self._rules: list[CancelRule | CostCancelRule | LaunchRule] = list(rules or [])
        for wt in launch or []:
            self._rules.append(LaunchRule(wt))

        # Public lifecycle counters — readable from run_campaign.py summaries
        self.completed: dict[str, int] = {}
        #: Of the completions, those ended with FINISH (see CampaignDecision).
        self.finished: dict[str, int] = {}
        self.cancelled: dict[str, int] = {}
        self.failed: dict[str, int] = {}

    # ── Overridable hooks ─────────────────────────────────────────────────────

    def on_complete(self, result: WorkflowResult) -> None:
        """Update lifecycle counters.  Override to add domain-specific tracking;
        call super().on_complete(result) to keep the base counts accurate.

        Subclasses that override __init__ without calling super().__init__() will
        not have these counters initialized; the method skips any counter that is
        not present as a dict so it never crashes in that case.
        """
        iv = vars(self)
        if result.returncode == 0:
            c = iv.get("completed")
            if isinstance(c, dict):
                c[result.workflow_type] = c.get(result.workflow_type, 0) + 1
            if getattr(result, "finished", False):
                f = iv.get("finished")
                if isinstance(f, dict):
                    f[result.workflow_type] = f.get(result.workflow_type, 0) + 1
        elif result.returncode == -1:
            c = iv.get("cancelled")
            if isinstance(c, dict):
                c[result.workflow_type] = c.get(result.workflow_type, 0) + 1
        else:
            c = iv.get("failed")
            if isinstance(c, dict):
                c[result.workflow_type] = c.get(result.workflow_type, 0) + 1

    def state(self) -> Any:
        """The controller's own state, saved in the campaign checkpoint (R1).

        Default: the completed / cancelled / failed counters, so goal_n keeps
        counting after a restart.  Override to add your own (call super() and
        extend the dict); return something JSON-serializable.
        """
        iv = vars(self)
        return {
            k: dict(iv[k])
            for k in ("completed", "cancelled", "failed")
            if isinstance(iv.get(k), dict)
        }

    def restore(self, state: Any) -> None:
        """Load what ``state()`` returned, when a campaign restarts from a checkpoint."""
        if not isinstance(state, dict):
            return
        for k in ("completed", "cancelled", "failed"):
            if isinstance(state.get(k), dict):
                setattr(self, k, {t: int(n) for t, n in state[k].items()})

    def get_summary(self) -> dict:
        """Return scientific aggregates collected during this campaign's run.

        Called once by the CM when the campaign completes; the result is stored
        in ``CampaignOutcome.summary``, which ``CampaignManager.run()`` returns.
        Override to expose domain-specific data (best score, score
        distribution, candidate list, etc.) so whoever plans the next campaign
        can use it.  Base implementation returns ``{}``.
        """
        return {}

    async def decide_async(self, obs: dict) -> PolicyResult:
        """Optional async decide(), for controllers that await a model or ADR (S1).

        If a subclass overrides it, AuCaM awaits it instead of calling decide(),
        with spec.decide_timeout_s as for decide(); on an error or timeout that
        cycle uses the built-in rules.  Not overridden: decide() is used.
        """
        raise NotImplementedError

    # Model usage (take_usage()) is charged to the campaign's ledger only if the
    # campaign limits that dimension, or with charge_usage = True.
    charge_usage: bool = False

    def take_usage(self) -> dict[str, float]:
        """Model usage since the last call, e.g. {"llm_tokens": 1200} (default: none)."""
        return {}

    def progress(self, result: WorkflowResult) -> float:
        """How much this finished workflow moved the campaign toward its goal.

        Default: 1.0 for a successful workflow of ``goal_type``, 0 otherwise.
        Override for a richer measure (e.g. the improvement of the best score)
        or to give partial credit to an intermediate step.  The workflows that
        led to this one get the same amount as credit (AllocationRecord.credit).
        """
        goal_type = vars(self).get("_goal_type")
        return 1.0 if result.returncode == 0 and result.workflow_type == goal_type else 0.0

    def is_goal_reached(self) -> bool:
        """Return True when the campaign goal has been met.
        Default: goal_n completions of goal_type.
        Override for domain-specific termination logic."""
        if self._goal_type is None or self._goal_n is None:
            return False
        return self.completed.get(self._goal_type, 0) >= self._goal_n

    def decide(self, obs: dict) -> PolicyResult:
        """Apply self._rules and check termination.
        Override or call _apply_rules() with a custom rule set."""
        return self._apply_rules(self._rules, obs)

    # ── Helpers available to subclasses ──────────────────────────────────────

    def _apply_rules(
        self,
        rules: list[CancelRule | CostCancelRule | LaunchRule],
        obs: dict,
    ) -> PolicyResult:
        """Apply a rule list against the current observation and return a PolicyResult.
        Subclass decide() can call this with self._rules or a custom list."""
        live_reports: dict = obs.get("live_reports", {})
        wf_types: dict = obs.get("wf_types", {})
        q: QueueSnapshot = obs["queue_snapshot"]

        decisions: dict[str, CampaignDecision] = {}
        requests: list[LaunchRequest] = []

        for rule in rules:
            if isinstance(rule, CancelRule):
                for wf_id, report in live_reports.items():
                    if wf_types.get(wf_id) == rule.workflow_type and rule.when(report):
                        logger.info(
                            "[CTRL] CancelRule(%s): cancelling %s score=%s",
                            rule.workflow_type,
                            wf_id,
                            f"{report.score:.3f}" if report.score is not None else "None",
                        )
                        decisions[wf_id] = CampaignDecision.CANCEL

            elif isinstance(rule, CostCancelRule):
                wf_spend: dict = obs.get("wf_spend", {})
                rule.forget(set(wf_types))
                for wf_id, wt in wf_types.items():
                    if wt != rule.workflow_type or wf_id in decisions:
                        continue
                    report = live_reports.get(wf_id)
                    score = report.score if report is not None else None
                    why = rule.check(wf_id, score, wf_spend.get(wf_id, {}))
                    if why is not None:
                        logger.info(
                            "[CTRL] CostCancelRule(%s): cancelling %s: %s",
                            rule.workflow_type,
                            wf_id,
                            why,
                        )
                        decisions[wf_id] = CampaignDecision.CANCEL

            elif isinstance(rule, LaunchRule) and not self.is_goal_reached():
                # Only enqueue when nothing is already queued for this type.
                # This prevents queue runaway when active=1 but completions stall:
                # each policy cycle would otherwise add another request indefinitely.
                if q.by_type.get(rule.workflow_type, 0) == 0:
                    requests.append(LaunchRequest.make(rule.workflow_type))

        # Terminate as soon as the goal is reached.  Active instances are
        # cancelled gracefully by _shutdown(); the remaining queue is cleared.
        terminate = self.is_goal_reached()
        return PolicyResult(
            decisions=decisions,
            launch_requests=requests,
            terminate=terminate,
        )

    # ── CM integration (unchanged) ────────────────────────────────────────────

    def observe(
        self,
        queue_snapshot: QueueSnapshot,
        budget: dict,
        running: dict[str, int] | None = None,
        **kwargs,
    ) -> dict:
        return dict(
            queue_snapshot=queue_snapshot,
            budget=budget,
            running=running or {},
            **kwargs,
        )

    def goals(self) -> list[Goal]:
        return []
