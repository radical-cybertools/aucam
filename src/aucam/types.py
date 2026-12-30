"""Core enumerations and data classes used throughout AuCaM."""

from __future__ import annotations

import math
import numbers
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

#: The resource amounts a charge rate can be derived from, and the budget
#: dimension each converts to at one unit per hour of run time.  A key outside
#: this mapping is an allocation AuCaM cannot price: the workflow still receives
#: it, but it adds nothing to what the workflow is charged.  WorkflowConfig warns
#: about such a key and reads this mapping to do it, so the pairs are written
#: once here rather than in both places.
CHARGEABLE_RESOURCES: dict[str, str] = {"cpus": "cpu_hours", "gpus": "gpu_hours"}


class WorkflowStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class CampaignDecision(StrEnum):
    CANCEL = "CANCEL"
    # End a running workflow because it is done -- its result is good enough,
    # and more time would not improve it.  Stopped exactly like CANCEL, but
    # counted as completed (returncode 0, WorkflowResult.finished).
    FINISH = "FINISH"
    PAUSE = "PAUSE"
    RESUME = "RESUME"
    NOOP = "NOOP"


class LaunchPriority(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    NORMAL = "NORMAL"
    LOW = "LOW"


@dataclass
class WorkflowResult:
    workflow_id: str
    workflow_type: str
    # 0 completed, -1 cancelled; a failure gives the ``returncode`` or
    # ``exit_code`` of the exception that ended the workflow (as
    # subprocess.CalledProcessError and RHAPSODY's TaskExecutionError have;
    # 128 + N for a program killed by signal N), or 1 if it has none.
    returncode: int
    wall_time_s: float
    # Last metrics snapshot the workflow emitted before finishing.
    # Empty dict if the workflow had no reporter or exited before its first emit.
    final_metrics: dict = field(default_factory=dict)
    # Per-block resource profile: keys include cpu_percent_avg, memory_percent_avg,
    # duration_s, node_id, etc.  Populated from telemetry JSONL correlation or, if
    # absent, from BlockProfiler/TaskProfiler data the workflow reported.  Empty dict when unavailable.
    resource_profile: dict = field(default_factory=dict)
    # Score of the workflow's last report (None if it never reported).
    final_score: Any = None
    # Actual resource spending charged to this workflow (cpu_hours, gpu_hours, …).
    # Charged per task (AsyncFlow telemetry) when available, otherwise from the
    # workflow's reported values or proration (see docs/budget.md).  Empty when
    # nothing was charged.
    spent: dict = field(default_factory=dict)
    # The spending limit this run was launched with (empty: none), and whether
    # AuCaM cancelled it for spending past that limit.
    spending_limit: dict = field(default_factory=dict)
    over_budget: bool = False
    # The allocation it was given (e.g. {"cpus": 8, "gpus": 1}): what it was
    # told it may use at once, and what it is charged by when it reports
    # nothing.  The engine's backend places its tasks on the nodes.
    resources: dict = field(default_factory=dict)
    # How a cancelled workflow ended: "graceful" — it received CANCEL and
    # exited on its own within its grace period; "forced" — AuCaM cancelled it
    # (no grace period, or it did not exit in time).  None if not cancelled.
    cancel: str | None = None
    # The controller ended it with FINISH: stopped early because it was done.
    # Counted as completed (returncode 0).
    finished: bool = False
    # Why the controller ended it (PolicyResult.reasons), for FINISH or CANCEL.
    reason: str | None = None


@dataclass
class LaunchRequest:
    workflow_type: str
    priority: LaunchPriority
    enqueued_at: float
    campaign_name: str = ""  # stamped by _CampaignInstance.enqueue()
    context: dict = field(default_factory=dict)
    requester: str = "unknown"
    # The controller's amount for this workflow: its spending limit (e.g.
    # {"cpu_hours": 2.0}) and resources (e.g. {"cpus": 8}).
    # None: the scheduler decides (SchedulingPolicy.size()).
    #
    # A spending limit here is the controller's intent, not the final figure:
    # it is a floor, and learning may raise it but never lower it.  Set
    # ``exact`` for a run that is deliberately larger or smaller than its type
    # usually is -- the spending limit named here is then used as given.
    spending_limit: dict | None = None
    resources: dict | None = None
    exact: bool = False

    @classmethod
    def make(
        cls,
        workflow_type: str,
        priority: LaunchPriority = LaunchPriority.NORMAL,
        *,
        context: dict | None = None,
        requester: str = "policy_agent",
        spending_limit: dict | None = None,
        resources: dict | None = None,
        exact: bool = False,
    ) -> LaunchRequest:
        return cls(
            workflow_type=workflow_type,
            priority=priority,
            enqueued_at=time.time(),
            context=context or {},
            requester=requester,
            spending_limit=spending_limit,
            resources=resources,
            exact=exact,
        )


# Resource keys (amounts in use at once); every other key in an allocation is a
# spending dimension (cpu_hours, gpu_hours, ...).
RESOURCE_KEYS = ("cpus", "gpus")


@dataclass
class Allocation:
    """What one workflow is given: a spending limit and resources in use at once."""

    spending_limit: dict[str, float] = field(default_factory=dict)
    resources: dict[str, float] = field(default_factory=dict)


@dataclass
class AllocationRecord:
    """One finished workflow, for learning how much each workflow should get.

    outcome  — "completed", "cancelled_at_limit" (it spent past its own
               limit), "cancelled" or "failed".
    source   — the workflow that led to this one (LaunchRequest.context
               ["source"]: a dependency trigger, or set by the controller).
    progress — how much it moved the campaign toward its goal itself
               (CampaignController.progress()).
    credit   — the progress of the workflows it led to, passed back along the
               chain (full credit to every earlier step); grows as they finish.
    pending  — True while workflows it led to are still queued or running, so
               its credit is not final yet.
    """

    workflow_id: str
    workflow_type: str
    outcome: str
    wall_time_s: float
    spending_limit: dict = field(default_factory=dict)
    resources: dict = field(default_factory=dict)
    spent: dict = field(default_factory=dict)
    source: str | None = None
    progress: float = 0.0
    credit: float = 0.0
    pending: bool = False
    finished_at: float = 0.0

    @property
    def total_progress(self) -> float:
        """Its own progress plus the credit passed back to it."""
        return self.progress + self.credit


@dataclass
class QueueSnapshot:
    total_queued: int
    by_priority: dict[str, int]
    by_type: dict[str, int]
    oldest_wait_s: float


@dataclass
class NodeResources:
    """Latest hardware utilization snapshot for one compute node."""

    backend: str
    node_id: str
    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    gpu_percent: float = 0.0
    disk_read_bytes: float = 0.0
    disk_write_bytes: float = 0.0
    net_sent_bytes: float = 0.0
    net_recv_bytes: float = 0.0


@dataclass
class TelemetrySnapshot:
    """Live telemetry surfaced to the controller each policy cycle.

    running_wall_s  — seconds each active workflow has been running,
                      keyed by wf_id; always populated from CM-internal state.
    node_resources  — latest CPU/GPU/memory readings per node, keyed by
                      "{backend}/{node_id}"; populated when Rhapsody telemetry
                      is enabled, empty otherwise.
    spent                — spending charged to this campaign so far (from the
                           ledger), keyed by budget dimension, e.g. "cpu_hours".
    running_consumption  — live resource consumption per active workflow,
                           keyed by wf_id → {"cpu_wall_seconds": float, ...};
                           uses workflow-reported cpu_seconds/gpu_seconds from
                           reporter.emit() when available, falls back to wall_s.
    wf_node              — maps each active wf_id to its node key
                           ("{backend}/{node_id}"), for workflows that report a
                           node_id metric. Used by controllers to correlate
                           node_resources with running workflows.
    """

    running_wall_s: dict[str, float] = field(default_factory=dict)
    node_resources: dict[str, NodeResources] = field(default_factory=dict)
    spent: dict[str, float] = field(default_factory=dict)
    running_consumption: dict[str, dict[str, float]] = field(default_factory=dict)
    wf_node: dict[str, str] = field(default_factory=dict)


@dataclass
class CampaignOutcome:
    """Summary of a finished campaign, returned by ``CampaignManager.run()``.

    An agent or script uses it to decide what to run next::

        outcome = await cm.run(spec)
        if not outcome.goal_reached:
            ...  # run again with adjusted parameters
        cancel_rate = (
            sum(outcome.cancelled.values()) /
            max(1, sum(outcome.completed.values()) + sum(outcome.cancelled.values()))
        )
    """

    campaign_name: str
    completed: dict[str, int]  # workflow_type → successful completions
    cancelled: dict[str, int]  # workflow_type → cancellations (returncode == -1)
    failed: dict[str, int]  # workflow_type → hard failures (other returncode)
    elapsed_s: float
    goal_reached: bool
    # Why the campaign ended: goals_satisfied, controller_terminate,
    # spending_limit, campaign_idle, consecutive_failures, goal_type_quarantined,
    # engine_shutdown or signal.
    exit_reason: str = "unknown"
    spent: dict[str, float] = field(default_factory=dict)  # actual resource consumption
    summary: dict = field(default_factory=dict)  # controller-provided scientific aggregates
    # Workflows cancelled for spending past their own spending limit.
    budget_cancels: int = 0
    # Launch requests dropped because their allocation did not fit the
    # remaining budget, with nothing else running.
    unfit_dropped: int = 0
    # Policy cycles where the controller's decide() or observe() failed or
    # timed out; AuCaM used its built-in rules for those cycles.
    controller_errors: int = 0
    # Model usage reported by the scheduling policy and controller
    # (take_usage()), e.g. {"llm_tokens": 5400}; charged to `spent` only if
    # the campaign limits that dimension or the object sets charge_usage.
    model_usage: dict[str, float] = field(default_factory=dict)
    # The campaign's goals when it ended, including changes the controller
    # made while it ran (Goal objects).
    goals: list = field(default_factory=list)
    # Reported values AuCaM had to drop or replace, by workflow type and
    # field: {"fast_sim": {"cpu_hours": 2}}.  A workflow misreporting its
    # spending or metrics shows up here rather than only in the log.
    report_issues: dict[str, dict[str, int]] = field(default_factory=dict)
    # Goal metric -> why it never had a usable value, naming the workflow
    # types involved.  A goal listed here could not be reached.
    goals_without_data: dict[str, str] = field(default_factory=dict)
    # Workflow type -> the first failure's error, one line.
    failure_examples: dict[str, str] = field(default_factory=dict)
    # Of the completions, those the controller ended with FINISH, per type.
    finished: dict[str, int] = field(default_factory=dict)
    # Workflow types set aside after failing without producing anything, and
    # why: nothing of these ran after that point.  A type listed here is a bug
    # in the campaign, not a poor result.
    quarantined: dict[str, str] = field(default_factory=dict)
    # Types that could never run because every source of their dependency was
    # set aside.
    stranded: dict[str, str] = field(default_factory=dict)
    # Launch requests dropped because their workflow type was set aside.
    quarantine_dropped: int = 0
    # Workflow type -> dimensions the campaign limits that AuCaM could not charge
    # it for: a completed workflow did not report them and no charge rate covers
    # them.  `spent` leaves them out, so the campaign may have spent more.
    uncharged: dict[str, list[str]] = field(default_factory=dict)
    # Why the controller stopped workflows (PolicyResult.reasons, for CANCEL and
    # FINISH): workflow type -> reason -> how many.
    stop_reasons: dict[str, dict[str, int]] = field(default_factory=dict)


def _as_finite_float(value: Any) -> float | None:
    """`value` as a finite float, or None if it cannot be one.

    An int can be too large to convert to a float, and `math.isfinite` raises
    OverflowError on such an int rather than returning False, so the
    conversion is guarded instead of tested.  Any real number counts, NumPy
    scalars included: np.float32 is not a float, unlike np.float64.
    """
    if not isinstance(value, numbers.Real):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None
