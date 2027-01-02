"""_CampaignInstance: manages the full lifecycle of one campaign."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, MutableMapping
from typing import Any

from . import _asyncflow
from ._accounting import AccountingMixin
from ._campaign_support import (  # noqa: F401 — also re-exported
    _as_finite_float,
    _call_in_thread,
    _charge_rate,
    _correlate_events,
    _DecideTimeoutError,
    _fold_report,
    _goal_key,
    _node_utilization,
    _reported_amount,
    _request_from_record,
    _request_problem,
    _request_record,
    _retrieve,
    _short_repr,
    _wants_context,
    _wants_reporter,
    _WorkflowInstance,
    logger,
)
from ._cancelling import CancelMixin, _finished_itself
from ._checkpointing import CheckpointMixin
from ._finishing import FinishMixin, _RelaunchWait
from ._launching import LaunchMixin
from .budget import BudgetAllocator
from .checkpoint import (
    CHECKPOINT_VERSION,
    FINISHED_EXIT_REASONS,
    ActiveWorkflowRecord,
    SavedRecord,
    archive_checkpoint,
    read_checkpoint,
    serialize_checkpoint,
)
from .controller import CampaignController, Goal, PolicyResult
from .queue import PRIORITY_RANK, WorkflowQueue
from .reporter import clean_report
from .scheduler import (
    BanditSchedulingPolicy,
    RankingSchedulingPolicy,
    SchedulingContext,
    SchedulingPolicy,
)
from .spec import CampaignSpec, WorkflowConfig
from .types import (
    AllocationRecord,
    CampaignDecision,
    LaunchPriority,
    LaunchRequest,
    NodeResources,
    TelemetrySnapshot,
    WorkflowResult,
)


async def _wait_for_event(event: asyncio.Event, timeout: float) -> None:
    """Wait until ``event`` is set; TimeoutError after ``timeout`` seconds.

    Not asyncio.wait_for(): on Python 3.11 it returns normally, and the
    cancellation is lost, if the task is cancelled just as the event is set.  A
    stop() or a SIGTERM that came at such a moment was ignored.
    """
    async with asyncio.timeout(timeout):
        await event.wait()


async def _finish_despite_cancel(work: asyncio.Future) -> bool:
    """Wait until ``work`` is done, even if the waiting task is cancelled.

    True if it was cancelled meanwhile; the caller raises CancelledError when it
    is through.  An exception of ``work`` is raised here.
    """
    cancelled = False
    while not work.done():
        try:
            await asyncio.wait({work})
        except asyncio.CancelledError:
            cancelled = True
    work.result()
    return cancelled


class _CampaignInstance(AccountingMixin, LaunchMixin, FinishMixin, CheckpointMixin, CancelMixin):
    """
    Runs one campaign: policy cycle + scheduler loop + workflow lifecycle.

    Every workflow runs as one AsyncFlow block on the engine AuCaM was given.
    """

    # Defaults at class level, so an instance built without __init__ (tests
    # do, to exercise one method) still answers for them.
    _telemetry: Any = None
    _telemetry_dir: str | None = None
    _backend_down_until: float = 0.0  # see _ask_backend

    def __init__(
        self,
        spec: CampaignSpec,
        allocator: BudgetAllocator,
        flow: Any,
        telemetry: Any = None,
        telemetry_dir: str | None = None,
    ) -> None:
        self.spec = spec
        self.name = spec.name
        self._allocator = allocator
        self._flow = flow
        # What start_telemetry returned, and the directory AuCaM asked it to
        # write its JSONL into: both given, not read back out of it.
        self._telemetry = telemetry
        self._telemetry_dir = telemetry_dir
        self._policy: SchedulingPolicy = (
            spec.scheduling_policy
            if spec.scheduling_policy is not None
            else BanditSchedulingPolicy()
        )
        if isinstance(self._policy, RankingSchedulingPolicy):
            self._policy._start_campaign()

        self._queue = WorkflowQueue(age_threshold_s=spec.age_threshold_s)
        self._active: dict[str, _WorkflowInstance] = {}
        self._goals: list[Goal] = list(spec.controller.goals())
        # [min, max] of each numeric metric (and the report score, as "score")
        # over successful workflows: the value of a goal whose metric the
        # observation does not hold.
        # Reported values AuCaM had to drop or replace: workflow type ->
        # field -> how many times.  Shown in the campaign summary so a
        # misreporting workflow is visible without reading the log.
        self._report_issues: dict[str, dict[str, int]] = {}
        # (wf_id, field) already counted in _report_issues.
        self._counted_report_issues: set[tuple[str, str]] = set()
        # Goal metric -> why it has no usable value (names the workflow types).
        self._goals_without_data: dict[str, str] = {}
        # Workflow type -> the first failure's error, one line.
        self._failure_examples: dict[str, str] = {}
        # Workflow type -> the controller's reason for stopping one -> how many.
        self._stop_reasons: dict[str, dict[str, int]] = {}
        self._metric_range: dict[str, list[float]] = {}
        # The same per workflow type, for a goal that names its types.
        self._metric_range_by_type: dict[str, dict[str, list[float]]] = {}
        # n-of-N goals: how many successful workflows have met each so far.
        self._goal_hits: dict[str, int] = {}

        # DAG state
        # _dep_satisfied: target types that have been "unlocked" (≥1 source succeeded)
        #   — guards enqueue() so requests for locked targets are held
        # _dep_pending:   requests queued before unlock; released on first trigger.
        #   Nothing running and nothing queued means nothing can release them, so
        #   they do not keep the campaign from going idle.
        # _dep_triggered: (source_wf_id, target_type) pairs already triggered;
        #   prevents the same source instance from firing twice
        self._dep_satisfied: set[str] = set()
        self._dep_pending: dict[str, list[LaunchRequest]] = {}
        self._dep_triggered: set[tuple[str, str]] = set()

        self._done = False
        self._slot_event = asyncio.Event()
        self._completion_event = asyncio.Event()  # set on each workflow done → early policy wake
        # Spending is kept in the BudgetAllocator ledger.
        self._allocator.open(self.name, spec.budget.spending)

        # Observability counters — surfaced in summary log at shutdown.
        self._instances_run = 0
        self._completed = 0
        self._cancelled = 0
        self._failed = 0
        self._consecutive_failures = 0  # failed in a row (max_consecutive_failures)
        # Set when a stop is decided, so nothing more launches before the
        # shutdown runs.
        self._stopping = False
        # Workflows that have finished, and how many of them a policy cycle has
        # taken into account since: the campaign may not end for its budget, or
        # for being idle, before its goals were checked against all of them.
        self._finished_n = 0
        self._finished_seen = 0
        self._budget_end_due = False  # ends for its budget after the next cycle
        self._in_cycle = False  # a policy cycle is running (decide() may take long)
        self._idle_end_due = False  # idle long enough, but that cycle may launch more
        self._stale_cancels = 0
        self._walltime_cancels = 0
        self._budget_cancels = 0  # runs cancelled for exceeding their own spending limit
        self._unfit_dropped = 0  # requests dropped: their allocation did not fit
        self._unfit_logged: set[int] = set()  # id() of queued requests logged as not fitting
        self._controller_errors = 0  # cycles where decide()/observe() failed or timed out
        self._cycle_errors = 0  # policy cycles that raised and were skipped
        # Since when reports cannot be read, and when that was last logged.
        self._unread_since: float | None = None
        self._unread_said = 0.0
        self._hook_errors: dict[str, int] = {}  # user hooks that raised, by hook
        self._finish_errors = 0  # workflows whose finish raised and were settled
        self._unknown_dropped = 0  # launch requests for unknown workflow types
        self._unknown_types: set[str] = set()
        # Types that keep failing: when each may be launched again.
        self._relaunch_waits: dict[str, _RelaunchWait] = {}
        self._relaunch_logged: set[str] = set()
        self._growth_warned: set[str] = set()  # types held at the policy's max_growth
        self._floor_warned: set[str] = set()  # types dropped for their budget_floor
        self._limit_warned: set[str] = set()  # types with a request limit of 0 or less
        # Workflow types set aside because they failed structurally: type -> why.
        # Not checkpointed, so a restart gives every type another chance.
        self._quarantined: dict[str, str] = {}
        self._goals_unmet: list[str] | None = None  # None: not checked yet
        # Structural failures in a row, per type (reset by a completion).
        self._structural_failures: dict[str, int] = {}
        # What AuCaM had no way to charge a completed workflow for: type -> dimensions.
        self._uncharged_types: dict[str, list[str]] = {}
        self._quarantine_dropped = 0  # requests dropped for a quarantined type
        # Types that can never unlock because a dependency source is quarantined.
        self._stranded: dict[str, str] = {}
        self._slow_decide: asyncio.Future | None = None  # decide() still running past its timeout
        # Workflows cancelled only because AuCaM or its engine stopped, by wf_id:
        # the final checkpoint keeps them (see _keep_interrupted).
        self._interrupted: dict[str, ActiveWorkflowRecord] = {}
        # Workflows told to PAUSE and not yet to RESUME, for the checkpoint.  By id,
        # not read off the instances: one that stopping AuCaM interrupted has none.
        self._paused_ids: set[str] = set()
        # Since when nothing runs but paused programs followed after a restart,
        # and whether that was said (see _check_adopted).
        self._only_paused_since: float | None = None
        self._only_paused_logged = False
        # Checkpoints: sequence of the latest one built and written (see _write_ckpt).
        self._ckpt_seq = 0
        self._ckpt_written = 0
        self._ckpt_lock = threading.Lock()
        # How many workflows may run now (<= max_concurrent_workflows) and the
        # smoothed node utilization, which is an observation for the controller.
        self._allowed = spec.budget.max_concurrent_workflows
        self._util: float | None = None
        self._load: dict | None = None
        # A scheduling policy's background refresh(), and model usage.
        self._has_refresh = type(self._policy).refresh is not SchedulingPolicy.refresh
        self._refresh_task: asyncio.Task | None = None
        # What run() waits for before it returns: the shutdown (one task, so a
        # signal cannot cut it short), and writes to the data backend still on
        # their way.
        self._shutdown_task: asyncio.Future | None = None
        self._backend_writes: set[asyncio.Future] = set()
        self._refresh_status: str | None = None  # ok / busy / timeout / error, for the log
        self._refreshed_types: set[str] = set()  # types queued at some refresh()
        self._last_obs: dict = {}
        self._model_usage: dict[str, float] = {}
        self._policy_cancels = 0  # CANCEL from controller (not auto-cancel)
        self._auto_cancelled: set[str] = set()  # wf_ids auto-cancelled this policy cycle
        self._policy_cycles = 0
        # Of those, the ones since this process started: _policy_cycles goes on
        # counting across a restart.
        self._cycles_this_run = 0
        self._exit_reason = "unknown"

        # Recent workflow results for SchedulingContext.history (newest last, capped).
        self._history: list[WorkflowResult] = []
        self._history_max: int = 50

        # Per-type observed cost stats for learned in-flight estimates.
        # {workflow_type: {dim: {"n": int, "mean": float}}}
        self._type_cost_stats: dict[str, dict[str, dict]] = {}
        # Per-type outcomes and total spending, all finished workflows.
        # {workflow_type: {"completed", "cancelled", "failed": int,
        #                  "spent": {dim: float}, "score_sum": float, "score_n": int}}
        self._type_totals: dict[str, dict] = {}
        # Amounts raised after a workflow of the type was cancelled at its own
        # limit (see SizingContext.raised): {type: {key: amount}}.
        self._type_raised: dict[str, dict[str, float]] = {}
        # Allocation history (step 2 of the allocation design note): one record
        # per finished workflow, and credit waiting for workflows not finished.
        self._allocations: list[AllocationRecord] = []
        self._alloc_by_id: dict[str, AllocationRecord] = {}
        self._alloc_rows: list[SavedRecord] = []  # _allocations as dicts and JSON
        self._pending_credit: dict[str, float] = {}
        # Per-type peak CPUs / GPUs in use at once, successful workflows:
        # {workflow_type: {key: {"n": int, "mean": float}}}
        self._type_resource_stats: dict[str, dict[str, dict]] = {}
        # (monotonic time, spent) at recent policy cycles, for the spending rate.
        self._spent_samples: deque[tuple[float, dict[str, float]]] = deque(maxlen=20)

        # Last telemetry snapshot — updated each policy cycle, used by _drain_queue.
        self._last_telemetry: TelemetrySnapshot = TelemetrySnapshot()
        self._events_read = 0  # how much of the event log _node_latest holds
        self._node_latest: dict[str, NodeResources] = {}  # per "{backend}/{node_id}"

        # Task-level accounting (requested resources × duration from AsyncFlow
        # task events).  _wf_tags maps an asyncflow.workflow_id tag (the wf_id,
        # or the uid of the AsyncFlow block a workflow runs in) to the wf_id.
        # _task_level holds workflows whose tasks are charged from events;
        # _task_usage is their charged spending so far.
        # _active_tasks tracks in-flight tasks for live burn-rate logging:
        #   task_uid → {"wf_id", "resources", "start_time"}
        self._wf_tags: dict[str, str] = {}
        self._task_level: set[str] = set()
        # Running workflows that started a task of their own, as seen in telemetry.
        self._ran_tasks: set[str] = set()
        self._task_usage: dict[str, dict[str, float]] = {}
        self._active_tasks: dict[str, dict] = {}
        # Task states from AsyncFlow events, for backlog visibility:
        # task_uid → (wf_id, state), state in _TASK_STATES.  Filled only while
        # telemetry is on (_tracking_tasks).
        self._task_states: dict[str, tuple[str, str]] = {}
        self._tracking_tasks = False
        self._subscription: _asyncflow.Subscription | None = None
        # Said once when the engine tags task events but omits their resources.
        self._warned_no_task_resources = False
        # Cost estimate set at launch (its limit), per running
        # workflow.  The in-flight estimate is always derived from it.
        self._estimates: dict[str, dict[str, float]] = {}

        # The campaign's workflow types: the spec's, and those the controller
        # adds while it runs (PolicyResult.add_workflows).
        self._workflows: dict[str, WorkflowConfig] = {w.name: w for w in spec.workflows}
        self._added_types: set[str] = set()
        self._add_refused: dict[str, str] = {}  # name -> why, so each reason is said once
        # After a restart: types the controller had added and has not added
        # again yet, and the restored requests waiting for them.
        self._types_to_add_again: set[str] = set()
        self._awaiting_config: dict[str, list[LaunchRequest]] = {}
        # Workflows of those types that were running, maybe still are.
        self._awaiting_resume: list[ActiveWorkflowRecord] = []

        # Since when a queued request, by id(), has gone unlaunched only because
        # its allocation did not fit what was left (CampaignSpec.reserve_after_s).
        self._no_room_since: dict[int, float] = {}

        # Determine which types start without waiting for a DAG dependency.
        target_types = {d.target for d in spec.dependencies}
        for wfc in spec.workflows:
            if wfc.name not in target_types or wfc.launch_on_start:
                self._dep_satisfied.add(wfc.name)

    # ── Public helpers ───────────────────────────────────────────────────────

    def _refuse_malformed(self, request: Any) -> bool:
        """Drop a launch request that could not be launched; True if it was.

        It comes from controller code or a model, and must cost neither the
        campaign nor the other requests made with it.
        """
        problem = _request_problem(request)
        if problem is None:
            return False
        name = str(getattr(request, "workflow_type", "?"))
        logger.error("[CM] %s: launch request for %r dropped: %s", self.name, name, problem)
        self._failure_examples.setdefault(name, f"launch request dropped: {problem}"[:200])
        return True

    def enqueue(self, request: LaunchRequest) -> None:
        if self._refuse_malformed(request):
            return
        # Stamp the owning campaign on the request (used in logs and checkpoints).
        if not request.campaign_name:
            request.campaign_name = self.name
        wf_type = request.workflow_type
        if wf_type in self._types_to_add_again:
            self._awaiting_config.setdefault(wf_type, []).append(request)
            return
        if wf_type not in self._workflows:
            # Not a type of this campaign (a typo, an AI policy's guess): it
            # could never run.
            self._unknown_dropped += 1
            if wf_type not in self._unknown_types:
                self._unknown_types.add(wf_type)
                logger.warning(
                    "[CM] launch request for unknown workflow type %r dropped "
                    "(from %s); known types: %s",
                    wf_type,
                    request.requester,
                    sorted(self._workflows),
                )
            return
        if wf_type in self._quarantined:
            # Set aside: it produced nothing the last times it ran.
            self._quarantine_dropped += 1
            return
        self._warn_unusable_limit(request)
        if self._is_waiting(request):
            # The same object again, as in [request] * 3: one more run.  The queue
            # tells its requests apart by identity, so it needs one of its own.
            request = dataclasses.replace(request, context=dict(request.context))
        if wf_type in self._dep_satisfied:
            self._queue.push(request)
            self._slot_event.set()
        else:
            self._dep_pending.setdefault(wf_type, []).append(request)

    def _is_waiting(self, request: LaunchRequest) -> bool:
        """Is this very object queued, or held by a dependency, already?"""
        held = self._dep_pending.get(request.workflow_type, ())
        return request in self._queue or any(r is request for r in held)

    # ── Internals ────────────────────────────────────────────────────────────

    def _wf_config(self, workflow_type: str) -> WorkflowConfig:
        try:
            return self._workflows[workflow_type]
        except KeyError:
            raise KeyError(f"Unknown workflow type: {workflow_type!r}") from None

    def _add_workflow(self, wfc: WorkflowConfig) -> None:
        """Add a workflow type to the running campaign (PolicyResult.add_workflows).

        A type that cannot be added is refused with one error in the log and
        in the campaign summary; the campaign goes on without it.  It is
        checked again each time, so the controller can add a corrected one
        under the same name.
        """
        name = getattr(wfc, "name", repr(wfc))
        known = self._workflows.get(name)
        if known is not None and known == wfc:
            return  # added already
        if not isinstance(wfc, WorkflowConfig):
            problem = f"add_workflows takes WorkflowConfig, not {type(wfc).__name__}"
        elif known is not None:
            if name not in self._add_refused:
                self._add_refused[name] = "already there"
                logger.warning(
                    "[CM] workflow type %r is already in the campaign and stays as it is; "
                    "add a changed one under a new name",
                    name,
                )
            return
        else:
            problem = "; ".join(_asyncflow.backend_problems(self._flow, wfc.backends))
        if problem:
            if self._add_refused.get(name) != problem:
                self._add_refused[name] = problem
                self._failure_examples[name] = f"not added: {problem}"
                logger.error("[CM] workflow type %r not added: %s", name, problem)
            return

        if self._add_refused.pop(name, None):
            self._failure_examples.pop(name, None)
        self._workflows[name] = wfc
        self._added_types.add(name)
        self._dep_satisfied.add(name)  # the spec's dependencies cannot name it
        self._unknown_types.discard(name)
        logger.info("[CM] %s: workflow type %r added", self.name, name)
        self._warn_limits_over_budget([wfc])
        self._warn_floor_over_limit([wfc])
        self.spec._warn_if_unchargeable([wfc])
        if name in self._types_to_add_again:
            # Added before the restart: its requests were restored.
            self._types_to_add_again.discard(name)
            mine = [rec for rec in self._awaiting_resume if rec.workflow_type == name]
            self._awaiting_resume = [r for r in self._awaiting_resume if r.workflow_type != name]
            for rec in mine:
                self._resume(rec)
            for request in self._awaiting_config.pop(name, []):
                self.enqueue(request)
        elif wfc.launch_on_start:
            self.enqueue(LaunchRequest.make(name, requester="cm:init"))

    def _running_by_type(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for inst in self._active.values():
            counts[inst.workflow_type] = counts.get(inst.workflow_type, 0) + 1
        return counts

    # ── Task-level accounting ───────────────────────────────────────────────

    # Task states, which the engine module derives from its events:
    #   blocked   — created, its dependencies have not finished yet
    #   waiting   — ready, not yet handed to the backend
    #   submitted — handed to the backend, not yet running (backend backlog)
    #   running   — the backend reports it running
    _TASK_STATES = ("blocked", "waiting", "submitted", "running")

    # ── Workflow launch ──────────────────────────────────────────────────────

    def _budget_view(self) -> dict:
        """The ledger view plus burn-down, passed to the controller as ``obs["budget"]``.

        Adds to each limited dimension in ``burn``:
          rate_per_hour  — spending charged per hour over the last (up to 20)
                           policy cycles; 0 in the first cycle;
          projected      — spent + in-flight + the estimated cost of queued requests;
          hours_to_limit — remaining / rate_per_hour (None while the rate is 0).
        and ``by_type``: per workflow type, finished-workflow counts, total and
        average spending, spending per completed workflow and mean final score.
        """
        view = self._allocator.campaign_view(self.name)
        now = time.monotonic()
        spent = view["spent"]
        self._spent_samples.append((now, dict(spent)))
        # Rate over the window of recent cycles; 0 until there are two samples
        # (a restored campaign's spending was not charged in this window).
        t0, spent0 = self._spent_samples[0]
        hours = max(now - t0, 1e-9) / 3600.0
        queued: dict[str, float] = {}
        for req in self._queue.candidates():
            wfc = self._wf_config(req.workflow_type)
            for k, v in self._held_estimate(req, self._run_limit(wfc, req)).items():
                if k != "wall_hours":
                    queued[k] = queued.get(k, 0.0) + float(v)
        for key, b in view["burn"].items():
            rate = max(0.0, spent.get(key, 0.0) - spent0.get(key, 0.0)) / hours
            b["rate_per_hour"] = rate
            b["projected"] = (
                spent.get(key, 0.0) + view["in_flight"].get(key, 0.0) + queued.get(key, 0.0)
            )
            b["hours_to_limit"] = b["remaining"] / rate if rate > 0 else None
        view["by_type"] = self._by_type()
        return view

    def _by_type(self) -> dict[str, dict]:
        """Per workflow type: finished-workflow counts, spending and mean score."""
        by_type: dict[str, dict] = {}
        for wt, t in self._type_totals.items():
            n = t["completed"] + t["cancelled"] + t["failed"]
            by_type[wt] = {
                "completed": t["completed"],
                "cancelled": t["cancelled"],
                "failed": t["failed"],
                "spent": dict(t["spent"]),
                "avg_cost": {k: v / n for k, v in t["spent"].items()} if n else {},
                "cost_per_completed": (
                    {k: v / t["completed"] for k, v in t["spent"].items()} if t["completed"] else {}
                ),
                "mean_score": t["score_sum"] / t["score_n"] if t["score_n"] else None,
            }
        return by_type

    def _budget_left(self) -> dict[str, float]:
        """Per limited dimension: the campaign's limit minus what it has spent."""
        spent = self._allocator.spent(self.name)
        return {
            k: float(v) - spent.get(k, 0.0) for k, v in self._allocator.limits(self.name).items()
        }

    # ── Scheduler loop ───────────────────────────────────────────────────────

    async def _scheduler_loop(self) -> None:
        _idle_since: float | None = None
        while not self._done:
            self._slot_event.clear()
            if _asyncflow.is_shut_down(self._flow):
                # Its owner, or a signal, shut the engine down: whatever is
                # launched now is cancelled at once, and would be relaunched
                # forever.
                logger.error("[CM] %s: the AsyncFlow engine was shut down", self.name)
                await self._shutdown(reason="engine_shutdown")
                return
            await self._drain_queue()
            if (
                not self._queue
                and not self._active
                and self._spending_limit_reached()
                and self._goals_up_to_date()
                and not self._done
            ):
                await self._shutdown(reason="spending_limit")
                return
            # Exit when the campaign is idle (CampaignSpec.idle_exit_s): queue
            # empty, nothing running, and at least one policy cycle has run since
            # AuCaM started, or restarted (so the controller had a chance to add
            # new requests, or its workflow types again, before we give up).
            # Requests held by a dependency do not count: only a workflow that
            # finishes could release them, and none is running.  Not while a
            # policy cycle runs: its decide() may be about to launch something.
            idle_after = self.spec.idle_exit_after()
            if (
                idle_after is not None
                and not self._queue
                and not self._active
                and self._cycles_this_run > 0
                and self._goals_up_to_date()
            ):
                if _idle_since is None:
                    _idle_since = time.monotonic()
                elif self._done or time.monotonic() - _idle_since < idle_after:
                    pass
                elif self._in_cycle:
                    self._idle_end_due = True  # the end of the cycle wakes this loop
                else:
                    self._warn_still_held()
                    await self._shutdown(reason="campaign_idle")
                    return
            else:
                _idle_since = None
            try:
                await _wait_for_event(self._slot_event, self._next_look())
            except TimeoutError:
                pass

    def _next_look(self) -> float:
        """Seconds until the scheduler looks again by itself: 2, or when a wait ends."""
        now = time.monotonic()
        waits = [w.due - now for w in self._relaunch_waits.values() if w.due > now]
        return min(2.0, *waits) if waits else 2.0

    def _held_requests(self) -> dict[str, int]:
        """Launch requests that are not in the queue yet, per workflow type.

        They wait for a dependency, or for the controller to add their type
        again after a restart.
        """
        held: dict[str, int] = {}
        for waiting in (self._dep_pending, self._awaiting_config):
            for wf_type, reqs in waiting.items():
                if reqs:
                    held[wf_type] = held.get(wf_type, 0) + len(reqs)
        return held

    def _warn_still_held(self) -> None:
        """Name the types that were asked for and never got past their dependency."""
        for wf_type, reqs in self._dep_pending.items():
            if reqs:
                logger.warning(
                    "[CM] %s: %d request(s) for %r never ran: no %s run passed the "
                    "condition of the dependency",
                    self.name,
                    len(reqs),
                    wf_type,
                    " / ".join(
                        repr(d.source) for d in self.spec.dependencies if d.target == wf_type
                    ),
                )

    def _goals_up_to_date(self) -> bool:
        """A policy cycle has checked the goals since the last workflow finished.

        A cycle can take long (decide() may await a model).  Ending the campaign
        meanwhile would report a goal that the last workflow reached as missed.
        """
        return self._finished_seen >= self._finished_n

    def _end_for_budget(self) -> None:
        """End with "spending_limit", once the goals have been checked."""
        if self._goals_up_to_date():
            self._start_shutdown("spending_limit")
        else:
            self._budget_end_due = True

    def _spending_limit_reached(self) -> bool:
        """Return True when actual + in-flight spending meets any campaign limit.

        The ledger counts each running workflow at its full spending limit
        (conservative, like SLURM job accounting); that is replaced by the
        actual amount when the workflow finishes.
        """
        hit = self._allocator.limit_reached(self.name)
        if hit is None:
            return False
        key, done, live, limit = hit
        if not getattr(self, "_spending_limit_logged", False):
            logger.info(
                f"[SCHEDULER-{self.name}] spending limit reached: "
                f"{key}: completed={done:.3f} "
                f"+ in-flight={live:.3f} >= {limit:.3f} — "
                f"no new workflows will be launched"
            )
            self._spending_limit_logged = True
        return True

    def _reservation(
        self, queued: list[LaunchRequest], counts: dict[str, int], caps: dict[str, int]
    ) -> LaunchRequest | None:
        """The request that a slot is kept for (CampaignSpec.reserve_after_s).

        The highest in priority, then the longest waiting, of those whose
        allocation has not fitted for that long.  While its type is at its limit
        it could not start anyway, so nothing is kept for it.

        A large workflow needs a bigger spending limit than a small one, so
        while smaller requests keep fitting and taking the slots, it can wait
        indefinitely.  This is about AuCaM's own queue and its own budget, not
        about what the nodes can hold -- the engine's backend decides that.
        """
        ids = {id(r) for r in queued}
        self._no_room_since = {i: t for i, t in self._no_room_since.items() if i in ids}
        after = self.spec.reserve_after_s
        if after is None:
            return None
        per_type_cap = self.spec.budget.max_concurrency_per_workflow
        due = [
            (PRIORITY_RANK[r.priority], self._no_room_since[id(r)], i, r)
            for i, r in enumerate(queued)
            if id(r) in self._no_room_since
            and time.monotonic() - self._no_room_since[id(r)] >= after
            and counts.get(r.workflow_type, 0) < caps.get(r.workflow_type, per_type_cap)
        ]
        return min(due)[-1] if due else None

    async def _drain_queue(self) -> None:
        """Select and launch workflow requests.

        CRITICAL-priority requests bypass the policy and launch immediately
        if a concurrency slot is available.  All other requests are passed to
        the SchedulingPolicy.select() call, which returns the subset to launch.
        Concurrency is limited by workflow counts; spending by the ledger.
        """
        if self._done or self._stopping:
            return
        if self._spending_limit_reached():
            if not self._active:
                self._end_for_budget()
            return

        max_concurrent = min(self.spec.budget.max_concurrent_workflows, self._allowed)
        if len(self._active) >= max_concurrent:
            return

        # A type that keeps failing waits; its requests stay queued, whatever
        # their priority.
        now = time.monotonic()
        all_candidates = [
            r
            for r in self._queue.candidates()
            if (wait := self._relaunch_waits.get(r.workflow_type)) is None or wait.due <= now
        ]
        if not all_candidates:
            return
        if self._has_refresh and any(
            r.workflow_type not in self._refreshed_types for r in all_candidates
        ):
            self._start_refresh()  # a type the policy has not seen yet

        # Separate CRITICAL (bypass policy) from normal candidates.
        critical = [r for r in all_candidates if r.priority == LaunchPriority.CRITICAL]
        normal = [r for r in all_candidates if r.priority != LaunchPriority.CRITICAL]

        # Running instances per type, updated as requests launch this round;
        # the per-type limit is enforced here for every request, whatever the
        # policy returns.
        caps = self._type_caps()
        per_type_cap = self.spec.budget.max_concurrency_per_workflow
        counts = self._running_by_type()
        launched = dropped = 0
        unfit: set[int] = set()  # id() of requests that did not fit the budget this round
        reserved = self._reservation(all_candidates, counts, caps)

        def _try(req: LaunchRequest) -> str:
            """Launch one request if it fits.

            Returns "full", "skip", "held", "launched", "unfit" or "dropped".

            A request starts only if spent + in-flight + its cost fits the
            campaign's limit in every dimension; one that does not fit stays
            queued, and a cheaper request may start instead.
            """
            nonlocal launched, dropped
            if len(self._active) >= max_concurrent:
                return "full"
            if counts.get(req.workflow_type, 0) >= caps.get(req.workflow_type, per_type_cap):
                return "skip"  # this type is full; others may still fit
            if (
                reserved is not None
                and PRIORITY_RANK[req.priority] > PRIORITY_RANK[reserved.priority]
            ):
                return "held"  # the slot is kept for the reserved request
            alloc = self._size(req)
            if alloc is None and self._active:
                # It does not fit now, but running workflows hold their full
                # limits and give back what they do not use: wait for them.
                unfit.add(id(req))
                self._no_room_since.setdefault(id(req), time.monotonic())
                if id(req) not in self._unfit_logged:
                    self._unfit_logged.add(id(req))
                    logger.info(
                        f"[SCHEDULER-{self.name}] WAIT {req.workflow_type}: its allocation "
                        f"does not fit what is left while others run; stays queued"
                    )
                return "unfit"
            if alloc is None:
                self._queue.remove_request(req)
                self._unfit_logged.discard(id(req))
                self._unfit_dropped += 1
                dropped += 1
                logger.info(
                    f"[SCHEDULER-{self.name}] DROP {req.workflow_type}: "
                    f"its allocation does not fit the remaining budget"
                )
                return "dropped"
            # B2b: budget_floor — drop if the spending_limit to be passed is below
            # the workflow's declared minimum viable budget.  The workflow would spin
            # up only to be immediately rejected inside (e.g. IMPRESS gate 5), so
            # we drop it here before it starts.
            wfc = self._wf_config(req.workflow_type)
            left = self._budget_left()
            for dim, floor_val in wfc.budget_floor.items():
                if alloc.spending_limit.get(dim, 0.0) < floor_val - 1e-12:
                    self._queue.remove_request(req)
                    self._unfit_logged.discard(id(req))
                    self._unfit_dropped += 1
                    if floor_val > left.get(dim, math.inf) + 1e-12:
                        # Only then is it the campaign's budget that is spent.
                        # A floor above what the type is given says nothing
                        # about what is left: others may run, and so may this
                        # type when a request names enough for it.
                        dropped += 1
                    # Once as a warning: a controller that asks again every cycle
                    # gets nothing, and with idle_exit_s=None it never ends.
                    first = req.workflow_type not in self._floor_warned
                    self._floor_warned.add(req.workflow_type)
                    logger.log(
                        logging.WARNING if first else logging.INFO,
                        f"[SCHEDULER-{self.name}] DROP {req.workflow_type}: "
                        f"spending_limit[{dim}]="
                        f"{alloc.spending_limit.get(dim, 0.0):.4g} < "
                        f"budget_floor {floor_val:.4g}",
                    )
                    return "dropped"
            cost = self._held_estimate(req, alloc.spending_limit)
            short = self._allocator.shortfall(self.name, cost)
            if short is not None:
                unfit.add(id(req))
                self._no_room_since.setdefault(id(req), time.monotonic())
                if id(req) not in self._unfit_logged:
                    self._unfit_logged.add(id(req))
                    key, need, left = short
                    logger.info(
                        f"[SCHEDULER-{self.name}] WAIT {req.workflow_type}: "
                        f"{key} cost {need:.4g} > remaining {left:.4g}; stays queued"
                    )
                return "unfit"
            self._queue.remove_request(req)
            self._unfit_logged.discard(id(req))
            self._launch(req, alloc)
            counts[req.workflow_type] = counts.get(req.workflow_type, 0) + 1
            launched += 1
            return "launched"

        if reserved is not None and not self._active:
            # Nothing runs, so nothing will give budget back: the reserved
            # request fits now or never.  It goes first, and if it does not fit
            # the slot is kept no longer -- the others would be held for good.
            _try(reserved)
            reserved = None

        queued_ids = {id(r) for r in self._queue.candidates()}  # not launched or dropped
        # CRITICAL requests always go first, no policy consultation.
        for req in (r for r in critical if id(r) in queued_ids):
            r = _try(req)
            if r == "full":
                break
            if req is reserved and r in ("launched", "dropped"):
                reserved = None

        # The policy selects from normal candidates for the remaining slots.
        # If some of its picks did not fit, it is asked again without them,
        # so a cheaper request can take the slot.
        pending = [r for r in normal if id(r) in queued_ids]
        while pending and len(self._active) < max_concurrent:
            selected = self._select(pending, self._scheduling_context(max_concurrent))
            if not selected:
                break
            outcomes = []
            for req in selected:
                r = _try(req)
                if r == "full":
                    break
                if req is reserved and r in ("launched", "dropped"):
                    reserved = None
                outcomes.append(r)
            picked = {id(r) for r in selected}
            pending = [r for r in pending if id(r) not in picked]
            if not any(r in ("unfit", "dropped", "held") for r in outcomes):
                break

        # Nothing running, and what was asked for no longer fits (dropped this
        # round, or every queued request too costly): the budget is spent.
        if not self._active and not launched and not self._done:
            queued = self._queue.candidates()
            if (queued and all(id(r) in unfit for r in queued)) or (not queued and dropped):
                self._end_for_budget()

    # ── Policy loop ──────────────────────────────────────────────────────────

    async def _policy_loop(self) -> None:
        while not self._done:
            # Wake either after policy_interval_s or immediately when any
            # workflow completes — whichever comes first.  The event is cleared
            # after the wait: one that completed during the last cycle must wake
            # this one, not wait for the next interval.
            try:
                await _wait_for_event(self._completion_event, self.spec.policy_interval_s)
            except TimeoutError:
                pass
            self._completion_event.clear()
            if self._done:
                break
            finished = self._finished_n
            self._in_cycle = True
            try:
                await self._run_policy_cycle()
            except asyncio.CancelledError:
                raise
            except Exception:
                # One bad cycle (a malformed report, a bug) must not end the
                # campaign: skip the rest of it and try again next interval.
                self._cycle_errors += 1
                logger.error(
                    "[CM] policy cycle failed (%d so far) — skipped",
                    self._cycle_errors,
                    exc_info=self._cycle_errors <= 3,  # traceback for the first few
                )
            finally:
                self._in_cycle = False
            if self._idle_end_due:
                self._idle_end_due = False
                self._slot_event.set()
            # Also after a cycle that failed, or the campaign could never end.
            if finished != self._finished_seen:
                self._finished_seen = finished
                self._slot_event.set()  # the scheduler may be waiting for this to end
            if self._budget_end_due and self._goals_up_to_date():
                self._budget_end_due = False
                # With requests queued, the scheduler decides whether they fit.
                if not self._active and not self._queue:
                    self._start_shutdown("spending_limit")

    # Longest AuCaM waits for one answer of the data backend.
    BACKEND_TIMEOUT_S = 10.0

    async def _ask_backend(self, call: Callable[..., Any], *args: Any) -> Any:
        """``await call(*args)``, a method of the data backend, for a limited time.

        A server that keeps the connection open but does not answer would
        otherwise stop the policy cycle, and the shutdown, for good.  After one
        timeout the backend counts as down for as long again, so that asking it
        about every workflow does not add up.
        """
        if time.monotonic() < self._backend_down_until:
            raise TimeoutError("the data backend did not answer a moment ago")
        try:
            async with asyncio.timeout(self.BACKEND_TIMEOUT_S):
                return await call(*args)
        except TimeoutError:
            self._backend_down_until = time.monotonic() + self.BACKEND_TIMEOUT_S
            raise TimeoutError(
                f"the data backend did not answer within {self.BACKEND_TIMEOUT_S:g} s"
            ) from None

    async def _collect_live_reports(self) -> dict:
        reports = {}
        asked = list(self._active)
        failed: list[Exception] = []
        for wf_id in asked:
            try:
                report = await self._ask_backend(self.spec.data_backend.get_report, wf_id)
            except Exception as exc:
                failed.append(exc)
                report = None
            # The workflow may have finished while get_report() was awaited
            # (a remote backend reads in a thread): it is no longer active.
            inst = self._active.get(wf_id)
            if report is not None and inst is not None:
                problems: list[str] = []
                report = clean_report(report, problems)
                problems.extend(getattr(report, "cleaned_fields", ()))
                self._note_report_problems(inst, problems)
                # It reports, so it runs -- since it emitted that report, not
                # since AuCaM read it: a policy cycle is policy_interval_s
                # apart (10 s in the HPC configs) and a remote read takes
                # longer still, and all of that would be charged as queue
                # time.  mark_running() ignores all but the first such
                # correction and clamps it into [launch, now].
                inst.mark_running(report.emitted_at, source="its first report")
                inst.last_report = report
                _fold_report(inst, report)
                reports[wf_id] = report
        self._note_unread_reports(len(asked), failed)
        return reports

    # While reports cannot be read, say so again this often.
    UNREAD_REPORTS_REMINDER_S = 60.0

    def _note_unread_reports(self, asked: int, failed: list[Exception]) -> None:
        """Say when the data backend stops answering, and when it answers again.

        Without this, a lost Redis or Dragon connection looks like workflows
        that stopped reporting.
        """
        now = time.monotonic()
        if failed:
            if self._unread_since is None:
                self._unread_since = now
            elif now - self._unread_said < self.UNREAD_REPORTS_REMINDER_S:
                return
            self._unread_said = now
            logger.warning(
                "[CM] %s: could not read the reports of %d of %d running workflow(s) from the "
                "data backend (%s: %s); until it answers, their scores and spending stay as "
                "last reported",
                self.name,
                len(failed),
                asked,
                type(failed[0]).__name__,
                failed[0],
            )
        elif asked and self._unread_since is not None:
            logger.warning(
                "[CM] %s: the data backend answers again, after %.0f s",
                self.name,
                now - self._unread_since,
            )
            self._unread_since = None

    def _allocation_dicts(self) -> list[dict]:
        """obs["allocations"]: a dict for each record, the controller's to change."""
        self._allocation_history()  # sets ``pending``
        return [
            # The dicts inside too: the checkpoint is written from these rows.
            {k: dict(v) if isinstance(v, dict) else v for k, v in row.data().items()}
            for row in self._allocation_rows()
        ]

    def _collect_telemetry(self) -> TelemetrySnapshot:
        running_wall_s = {wf_id: inst.run_seconds() for wf_id, inst in self._active.items()}
        # wf_id → "{backend}/{node_id}", from the node_id a workflow reports.
        wf_node: dict[str, str] = {}

        telemetry = self._telemetry
        if telemetry is not None:
            try:
                event_log = _asyncflow.event_log(telemetry)
                # Latest ResourceUpdate per node, from the events since the last
                # cycle: the log holds every event since the telemetry started.
                if len(event_log) < self._events_read:
                    self._events_read = 0  # another log
                    self._node_latest = {}
                new = event_log[self._events_read :]
                self._events_read += len(new)
                latest = {
                    f"{ev.backend}/{ev.node_id}": ev
                    for ev in new
                    if ev.event_type == _asyncflow.RESOURCE_UPDATE
                }
                for key, ev in latest.items():
                    self._node_latest[key] = NodeResources(
                        backend=ev.backend,
                        node_id=ev.node_id,
                        cpu_percent=getattr(ev, "cpu_percent", 0.0),
                        memory_percent=getattr(ev, "memory_percent", 0.0),
                        gpu_percent=getattr(ev, "gpu_percent", 0.0),
                        disk_read_bytes=getattr(ev, "disk_read_bytes", 0.0),
                        disk_write_bytes=getattr(ev, "disk_write_bytes", 0.0),
                        net_sent_bytes=getattr(ev, "net_sent_bytes", 0.0),
                        net_recv_bytes=getattr(ev, "net_recv_bytes", 0.0),
                    )
            except Exception:
                logger.debug("[CM] Failed to read Rhapsody resource events", exc_info=True)
        node_resources = dict(self._node_latest)

        # Per-workflow live consumption — from reported metrics or wall_s fallback.
        running_consumption: dict[str, dict[str, float]] = {}
        for wf_id, inst in self._active.items():
            wall_s = running_wall_s[wf_id]
            report = inst.last_report
            if report is not None and report.metrics:
                cpu_s = _reported_amount(report.metrics.get("cpu_seconds"))
                cpu_s = wall_s if cpu_s is None else cpu_s
                gpu_s = report.metrics.get("gpu_seconds")
                # Normalize the node: workflow may report FQDN ("cn106.hpc.example.edu")
                # while node_resources keys use "{backend}/{short}" ("dragon/cn106").
                # Match by short hostname so the formats align.
                reported_node = report.metrics.get("node_id")
                if isinstance(reported_node, str) and reported_node and wf_id in self._active:
                    short = reported_node.split(".")[0]
                    matched = next(
                        (k for k in node_resources if k.rsplit("/", 1)[-1] == short), None
                    )
                    wf_node[wf_id] = matched if matched else reported_node
            else:
                cpu_s = wall_s
                gpu_s = None
            consumption: dict[str, float] = {"cpu_wall_seconds": cpu_s}
            gpu_s = _reported_amount(gpu_s)
            if gpu_s is not None:
                consumption["gpu_wall_seconds"] = gpu_s
            # Spending so far from the resources it holds × elapsed time.
            elapsed_h = wall_s / 3600.0
            for key, rate in inst.charge_rate.items():
                consumption[key] = rate * elapsed_h
            running_consumption[wf_id] = consumption

            # Live in-flight update for workflows not charged per task (those
            # update the ledger per task in _on_task_event and are skipped here).
            # These workflows are charged only when they finish, so nothing of
            # theirs is in `spent` yet: in-flight must hold their full expected
            # cost (consumed so far + still to come), never less than the launch
            # estimate.  It grows when a workflow reports, or runs, beyond it.
            if wf_id not in self._task_level:
                est = self._estimates.get(wf_id, {})
                expected = {k: v for k, v in est.items() if k != "wall_hours"}
                metrics = report.metrics if report is not None and report.metrics else {}
                for key, base in list(expected.items()):
                    reported_val = _reported_amount(metrics.get(key))
                    if reported_val is not None:
                        expected[key] = max(base, reported_val)
                    elif key in inst.charge_rate:
                        expected[key] = max(base, inst.charge_rate[key] * elapsed_h)
                if expected:
                    self._allocator.set_in_flight(self.name, wf_id, expected)

        return TelemetrySnapshot(
            running_wall_s=running_wall_s,
            node_resources=node_resources,
            spent=self._allocator.spent(self.name),
            running_consumption=running_consumption,
            wf_node=wf_node,
        )

    # ── Adopting workflows that outlived a restart ───────────────────────

    @property
    def goals(self) -> list[Goal]:
        """The campaign's goals as they are now (including the controller's changes)."""
        return list(self._goals)

    def _observe(self, **kwargs) -> dict:
        """Call the controller's observe(); on an error use the base observe()."""
        ctrl = self.spec.controller
        try:
            obs = ctrl.observe(**kwargs)
            if not isinstance(obs, MutableMapping):
                raise TypeError(f"observe() returned {type(obs).__name__}, not a dict")
            return obs
        except Exception as exc:
            self._controller_errors += 1
            logger.warning(
                "[POLICY-%s] observe() raised %s: %s — using the built-in observe this cycle",
                self.name,
                type(exc).__name__,
                exc,
                exc_info=self._controller_errors == 1,
            )
            return CampaignController.observe(ctrl, **kwargs)

    async def _decide(self, obs: dict) -> tuple[PolicyResult, str]:
        """Call the controller's decide(); on an error or timeout use the built-in rules.

        An exception in decide() must not end the policy loop.  With
        ``spec.decide_timeout_s`` set, decide() runs in a thread; if it is not done
        in time, this cycle uses the built-in rules (the controller's own
        ``launch`` / ``LaunchRule`` / ``CancelRule`` and goal, as the base
        ``CampaignController.decide()`` applies them), and later cycles do too
        until the slow call returns.  Returns the result and which decide made it,
        for the [POLICY] log line: "controller" or "fallback(<why>)".
        """
        ctrl = self.spec.controller
        timeout = self.spec.decide_timeout_s
        if self._slow_decide is not None and not self._slow_decide.done():
            why = "busy"
            logger.warning(
                "[POLICY-%s] decide() from an earlier cycle is still running"
                " — using the built-in rules this cycle",
                self.name,
            )
        else:
            self._slow_decide = None
            try:
                if type(ctrl).decide_async is not CampaignController.decide_async:
                    # An async decide (e.g. one that awaits a model or ADR).
                    task = asyncio.ensure_future(ctrl.decide_async(obs))
                    task.add_done_callback(_retrieve)
                    if timeout is None:
                        result = await task
                    else:
                        done, _ = await asyncio.wait({task}, timeout=timeout)
                        if not done:
                            self._slow_decide = task
                            raise _DecideTimeoutError
                        result = task.result()
                elif timeout is None:
                    result = ctrl.decide(obs)
                else:
                    fut = _call_in_thread(ctrl.decide, obs)
                    done, _ = await asyncio.wait({fut}, timeout=timeout)
                    if not done:
                        self._slow_decide = fut
                        raise _DecideTimeoutError
                    result = fut.result()
                if not isinstance(result, PolicyResult):
                    raise TypeError(f"decide() returned {type(result).__name__}, not PolicyResult")
                return result, "controller"
            except _DecideTimeoutError:
                why = "timeout"
                self._controller_errors += 1
                logger.warning(
                    "[POLICY-%s] decide() took longer than %g s — using the built-in rules"
                    " until it returns",
                    self.name,
                    timeout,
                )
            except Exception as exc:
                why = "error"
                self._controller_errors += 1
                logger.warning(
                    "[POLICY-%s] decide() raised %s: %s — using the built-in rules this cycle",
                    self.name,
                    type(exc).__name__,
                    exc,
                    exc_info=self._controller_errors == 1,  # traceback once
                )
        try:
            return CampaignController.decide(ctrl, obs), f"fallback({why})"
        except Exception as exc:
            # e.g. a controller that never called CampaignController.__init__().
            logger.warning(
                "[POLICY-%s] built-in rules failed too (%s: %s) — no decisions this cycle",
                self.name,
                type(exc).__name__,
                exc,
            )
            return PolicyResult(), f"fallback({why}, none)"

    async def _run_policy_cycle(self) -> None:
        self._policy_cycles += 1
        self._cycles_this_run += 1
        now = time.time()
        live_reports = await self._collect_live_reports()
        for inst in self._active.values():
            self._note_peak_use(inst)
        self._check_adopted(live_reports, now)
        telemetry = self._collect_telemetry()
        self._last_telemetry = telemetry  # cache for _drain_queue
        tasks = self._task_observation()
        self._update_load(telemetry, tasks)
        obs = self._observe(
            queue_snapshot=self._queue.snapshot(),
            budget=self._budget_view(),
            # allocations: the allocation history (AllocationRecord as dicts).
            allocations=self._allocation_dicts(),
            running=self._running_by_type(),
            live_reports=live_reports,
            telemetry=telemetry,
            # wf_types: wf_id → workflow_type; lets controllers identify
            # which workflow type each live report belongs to.
            wf_types={wf_id: inst.workflow_type for wf_id, inst in self._active.items()},
            # learned_cost: workflow_type → mean spending of its successful
            # workflows, per dimension, once 3 have finished.
            learned_cost={
                wt: {k: s["mean"] for k, s in st.items() if s["n"] >= self.spec.min_cost_samples}
                for wt, st in self._type_cost_stats.items()
                if any(s["n"] >= self.spec.min_cost_samples for s in st.values())
            },
            # wf_spend: wf_id → spending so far per dimension (best source
            # available); used by CostCancelRule.
            wf_spend=self._wf_spend(now),
            # tasks: AsyncFlow task counts (waiting / submitted / running);
            # None without telemetry.
            tasks=tasks,
            # load: node utilization, tasks waiting and how many workflows may
            # run now; None without telemetry.
            load=self._load,
            # quarantined: workflow_type -> why it was set aside.  Requests for
            # these are dropped, so a controller should stop asking for them.
            quarantined=dict(self._quarantined),
        )
        # goals_unmet: names of the Goals not met yet.  Set after observe(),
        # because a goal's value may come from what observe() returns.
        obs["goals_unmet"] = self._unmet_goals(obs)
        # held_requests: requests not in the queue yet, per type.  Set here so a
        # controller with its own observe() has it too: LaunchRule reads it.
        obs["held_requests"] = self._held_requests()
        obs.setdefault("quarantined", dict(self._quarantined))  # and this one
        # paused: wf_ids waiting for a RESUME.  After a restart it is the only
        # thing that tells a controller which of them it still has to resume.
        obs.setdefault("paused", [wf_id for wf_id, i in self._active.items() if i.paused])
        try:
            result, decided_by = await self._decide(obs)
        finally:
            # Its tokens are spent whether or not the decision came back.
            self._collect_usage(self.spec.controller)
        self._last_obs = obs
        if self._stopping:
            return  # the campaign ended meanwhile: too late to act on the decision
        self._apply_auto_cancels(result, live_reports, now)
        if self._campaign_limit_hit(now):
            reached = self._declared_goals_met(obs)
            await self._shutdown(reason="goals_satisfied" if reached else "spending_limit")
            return

        active_count = len(self._active)
        logger.info(
            f"[POLICY-{self.name}] cycle: "
            f"active={active_count} queued={len(self._queue)} "
            f"decisions={len(result.decisions)} "
            f"launches={len(result.launch_requests)} "
            f"terminate={result.terminate} "
            f"decide={decided_by}"
            + (f" refresh={self._refresh_status}" if self._has_refresh else "")
            + (
                f" allowed={self._allowed}/{self.spec.budget.max_concurrent_workflows}"
                if self._load
                else ""
            )
            + (
                f" tasks: blocked={obs['tasks'].get('blocked', 0)} waiting={obs['tasks']['waiting']} "
                f"submitted={obs['tasks']['submitted']} running={obs['tasks']['running']}"
                if obs.get("tasks")
                else ""
            )
        )
        bv = self._allocator.campaign_view(self.name)
        spent = bv.get("spent", {})
        in_flight = bv.get("in_flight", {})
        frac = self._allocator.spending_fraction(self.name)
        if spent or in_flight:
            logger.info(
                "[SPEND] campaign=%s  spent_cpu_h=%.4f  spent_gpu_h=%.4f"
                "  in_flight_cpu_h=%.4f  in_flight_gpu_h=%.4f%s  budget_used=%.1f%%",
                self.name,
                spent.get("cpu_hours", 0.0),
                spent.get("gpu_hours", 0.0),
                in_flight.get("cpu_hours", 0.0),
                in_flight.get("gpu_hours", 0.0),
                "".join(  # other dimensions, e.g. llm_tokens
                    f"  spent_{k}={spent.get(k, 0.0):.4g}  in_flight_{k}={in_flight.get(k, 0.0):.4g}"
                    for k in sorted((set(spent) | set(in_flight)) - {"cpu_hours", "gpu_hours"})
                ),
                frac * 100,
            )

        decisions = dict(result.decisions)
        for wf_id, inst in self._active.items():
            if inst.cancel_mode is not None:
                # It is being stopped: a PAUSE or RESUME now would overwrite the
                # CANCEL it has not read yet.  The decision is moot either way.
                inst.unsent_signal = None
                continue
            if inst.unsent_signal and decisions.get(wf_id) in (None, CampaignDecision.NOOP):
                decisions[wf_id] = inst.unsent_signal
        for wf_id, decision in decisions.items():
            inst = self._active.get(wf_id)
            if inst is None or inst.future.done():
                continue
            if decision in (CampaignDecision.CANCEL, CampaignDecision.FINISH):
                if inst.cancel_mode is not None:
                    continue  # already being stopped
                inst.reason = result.reasons.get(wf_id) or inst.reason
                if decision == CampaignDecision.FINISH:
                    # Stopped the same way, but it is done, not abandoned: it
                    # counts as completed, and no cancel counter moves.
                    inst.finish = True
                    logger.info(
                        f"[WORKFLOW-{wf_id}] FINISH (policy)"
                        + (f": {inst.reason}" if inst.reason else "")
                    )
                    await self._cancel(inst)
                    continue
                # Auto-cancels (stale, wall time, spending limit) have their own counters.
                auto = wf_id in self._auto_cancelled
                logger.info(
                    f"[WORKFLOW-{wf_id}] CANCEL ({'auto' if auto else 'policy'})"
                    + (f": {inst.reason}" if inst.reason else "")
                )
                await self._cancel(inst)
                if not auto:
                    self._policy_cancels += 1
            elif decision in (CampaignDecision.PAUSE, CampaignDecision.RESUME):
                if inst.cancel_mode is not None:
                    # A backend holds one signal per workflow, so this would
                    # overwrite the CANCEL it has not read yet: the workflow
                    # would wait for a RESUME that never comes and be killed at
                    # the end of its grace period, having saved nothing.
                    logger.info(
                        f"[WORKFLOW-{wf_id}] {decision.value} ignored — it is being stopped"
                    )
                    continue
                wfc = self._wf_config(inst.workflow_type)
                if not wfc.supports_pause:
                    logger.warning(
                        f"[WORKFLOW-{wf_id}] {decision.value} ignored — "
                        f"{inst.workflow_type!r} has supports_pause=False"
                    )
                else:
                    await self._send_pause_or_resume(inst, decision, wfc.pause_timeout_s)

        if self._stopping:
            # It ended while a signal was sent.  A checkpoint written now could
            # replace the final one, and the next run would resume this campaign.
            return

        if result.cancel_queued:
            for wf_type, count in result.cancel_queued.items():
                removed = self._queue.remove_by_type(wf_type, count)
                if removed:
                    logger.info(f"[POLICY-{self.name}] evicted {removed} queued {wf_type}")

        for wfc in result.add_workflows:  # before requests, which may name them
            self._add_workflow(wfc)

        for req in result.launch_requests:
            if len(self._queue) >= self.spec.max_queue_depth:
                logger.warning(
                    f"[POLICY-{self.name}] queue depth {len(self._queue)} at max_queue_depth "
                    f"({self.spec.max_queue_depth}); enqueuing {req.workflow_type} anyway"
                )
            self.enqueue(req)

        self._start_refresh()

        if result.goals:
            by_name = {g.name: g for g in self._goals}
            for g in result.goals:
                by_name[g.name] = g
            self._goals = list(by_name.values())
        if result.remove_goals:
            drop = set(result.remove_goals)
            self._goals = [g for g in self._goals if g.name not in drop]

        # Write checkpoint after decisions are applied, before potentially
        # shutting down — so the checkpoint reflects the post-cycle state.
        # Build the snapshot in the event loop (thread-safe), then write to
        # disk in a thread so the I/O doesn't stall the policy cycle.
        if self.spec.checkpoint_dir is not None:
            try:
                # Serialized here, in the loop: the thread gets only text.
                text = serialize_checkpoint(self._build_checkpoint())
            except Exception:
                # The goals below must be checked whatever a checkpoint holds.
                logger.warning(
                    "[CKPT] %s: no checkpoint in this policy cycle", self.name, exc_info=True
                )
            else:
                self._ckpt_seq += 1
                asyncio.ensure_future(
                    asyncio.get_event_loop().run_in_executor(
                        None, self._write_ckpt, self._ckpt_seq, self._checkpoint_path(), text
                    )
                )

        if result.terminate:
            # The controller's own goal (goal_type / goal_n, or a custom
            # is_goal_reached()) counts as a goal: one reason for "goal reached".
            # A controller that stops with Goals still unmet has stopped the
            # campaign, not reached its goal.
            try:
                reached = bool(self.spec.controller.is_goal_reached())
            except Exception:  # e.g. no CampaignController.__init__()
                reached = False
            met = self._check_goals(obs)
            if reached and result.goals and not met:
                # Its goal was reached in the very cycle that it set new ones:
                # those are part of the goal now, so carry on until they are met.
                return
            if reached and met:
                logger.info(f"[CM] {self.name}: controller's goal reached")
                await self._shutdown(reason="goals_satisfied")
            else:
                logger.info(f"[CM] {self.name}: controller requested terminate")
                await self._shutdown(reason="controller_terminate")
            return

        if self._goals and self._check_goals(obs) and not self._count_goal_pending():
            logger.info(f"[CM] {self.name}: all goals satisfied")
            await self._shutdown(reason="goals_satisfied")

    # ── Keeping the backlog in hand ──────────────────────────────────────

    @property
    def _campaign_uses_gpus(self) -> bool:
        """Whether any workflow type is charged in GPU hours.

        Only the utilization readout needs this, to decide whether a node's GPU
        percent is worth reporting beside its CPU percent.  It asks for the
        effective rate, so a type that says ``resources={"gpus": N}`` counts as
        much as one that declares ``cost_rate={"gpu_hours": N}``.
        """
        return any(
            "gpu_hours" in _charge_rate(w.resources, w.cost_rate) for w in self._workflows.values()
        )

    def _update_load(self, telemetry: Any, tasks: dict | None) -> None:
        """Set how many workflows may run now from the backend's task backlog.

        This is not about how busy the nodes are -- the engine's backend places
        tasks and decides what its nodes can hold.  It is about AuCaM not
        handing the backend more work than it can absorb: tasks piling up
        unstarted means the campaign has launched more workflows than the
        allocation can work through, and launching more would only lengthen the
        queue.

        Above max_waiting_tasks ready but not running yet (not yet handed to the
        backend, or queued in it): allow a quarter fewer (at least one fewer,
        never below 1).  At or below half of it: allow one more, up to
        max_concurrent_workflows.  Between the two, hold.  Tasks still blocked
        by their dependencies do not count, since more resources would not start
        them.  Without telemetry there are no task counts and nothing changes.

        Node utilization reaches the controller in
        ``obs["load"]["utilization"]`` when telemetry has it, as an observation
        to decide on rather than something AuCaM launches by.
        """
        b = self.spec.budget
        cap = b.max_concurrent_workflows
        nodes = getattr(telemetry, "node_resources", None) or {}
        util_now = _node_utilization(nodes, gpus=self._campaign_uses_gpus)
        if util_now is not None:
            self._util = util_now if self._util is None else 0.5 * self._util + 0.5 * util_now
        backlog = (
            None if tasks is None else int(tasks.get("waiting", 0)) + int(tasks.get("submitted", 0))
        )
        if backlog is None:
            self._allowed, self._load = cap, None
            return
        max_wait = b.max_waiting_tasks if b.max_waiting_tasks is not None else 2 * cap
        prev = self._allowed
        if backlog > max_wait:
            self._allowed = max(1, min(prev - 1, int(prev * 0.75)))
        elif backlog <= max_wait // 2:
            self._allowed = min(cap, prev + 1)
        self._allowed = min(self._allowed, cap)
        self._load = {
            "utilization": self._util,
            "waiting_tasks": backlog,
            "allowed": self._allowed,
            "max": cap,
        }
        if self._allowed != prev:
            logger.info(
                "[LOAD-%s] workflows allowed %d → %d (tasks waiting=%d, max=%d)",
                self.name,
                prev,
                self._allowed,
                backlog,
                max_wait,
            )

    # ── Background refresh() and model usage ────────────────────────────

    def _scheduling_context(self, max_concurrent: int) -> SchedulingContext:
        return SchedulingContext(
            running_by_type=self._running_by_type(),
            max_concurrency=max_concurrent,
            max_concurrency_per_type=self.spec.budget.max_concurrency_per_workflow,
            max_running_by_type=self._type_caps(),
            telemetry=self._last_telemetry,
            history=list(self._history),
            policy_cycles=self._policy_cycles,
            campaign_name=self.name,
            budget_remaining_fraction=1.0 - self._allocator.spending_fraction(self.name),
            budget_left=self._budget_left(),
        )

    def _start_refresh(self) -> None:
        """Run the scheduling policy's refresh() in the background (one at a time)."""
        if not self._has_refresh or self._done:
            return
        if self._refresh_task is not None and not self._refresh_task.done():
            self._refresh_status = "busy"
            return
        queued = self._queue.candidates()
        self._refreshed_types |= {r.workflow_type for r in queued}
        ctx = self._scheduling_context(self.spec.budget.max_concurrent_workflows)
        self._refresh_task = asyncio.ensure_future(self._refresh(ctx, queued, self._last_obs))

    async def _refresh(self, ctx: SchedulingContext, queued: list, obs: dict) -> None:
        policy = self._policy
        try:
            await asyncio.wait_for(policy.refresh(ctx, queued, obs), policy.refresh_timeout_s)
            self._refresh_status = "ok"
        except TimeoutError:
            self._refresh_status = "timeout"
            logger.warning(
                "[POLICY-%s] scheduling policy refresh() took longer than %g s — cancelled",
                self.name,
                policy.refresh_timeout_s,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._refresh_status = "error"
            logger.warning(
                "[POLICY-%s] scheduling policy refresh() raised %s: %s",
                self.name,
                type(exc).__name__,
                exc,
            )
        finally:
            self._collect_usage(policy)
        self._slot_event.set()  # let the scheduler use the new result

    def _collect_usage(self, obj: Any) -> None:
        """Add the model usage obj reports (take_usage()); charge it if opted in."""
        try:
            usage = {k: float(v) for k, v in (obj.take_usage() or {}).items() if v}
        except Exception:
            logger.warning("[CM] %s.take_usage() raised", type(obj).__name__, exc_info=True)
            return
        if not usage:
            return
        for k, v in usage.items():
            self._model_usage[k] = self._model_usage.get(k, 0.0) + v
        limits = self.spec.budget.spending or {}
        charged = {
            k: v for k, v in usage.items() if k in limits or getattr(obj, "charge_usage", False)
        }
        if charged:
            self._allocator.record(self.name, charged)
        logger.info(
            "[SPEND] model usage  by=%s  %s%s",
            type(obj).__name__,
            "  ".join(f"{k}={v:.6g}" for k, v in usage.items()),
            "  (charged)" if charged else "",
        )

    @property
    def model_usage(self) -> dict[str, float]:
        """Model usage reported by the policy and controller."""
        return dict(self._model_usage)

    def _record_metrics(self, _inst: _WorkflowInstance) -> None:
        """Fold a successful workflow's own best values into the campaign's
        ranges, for all types and for its own, and count it toward n-of-N goals."""
        if not _inst.metric_best:
            return
        by_type = self._metric_range_by_type.setdefault(_inst.workflow_type, {})
        for key, (low, high) in _inst.metric_best.items():
            for ranges in (self._metric_range, by_type):
                rng = ranges.get(key)
                if rng is None:
                    ranges[key] = [low, high]
                else:
                    rng[0], rng[1] = min(rng[0], low), max(rng[1], high)
        for goal in self._goals:
            if goal.count <= 1:
                continue  # one workflow is enough: the range already says so
            if goal.workflows and _inst.workflow_type not in goal.workflows:
                continue
            rng = _inst.metric_best.get(goal.metric)
            if rng is None:
                continue
            value = rng[0] if goal.direction == "minimize" else rng[1]
            if goal.satisfied(value):
                key = _goal_key(goal)
                self._goal_hits[key] = self._goal_hits.get(key, 0) + 1

    # Completed workflows, of the types a goal counts, to wait for before
    # reporting the goal as having no usable value (see _check_goals).
    GOAL_DATA_PATIENCE = 3

    def _note_report_problems(self, inst: _WorkflowInstance, problems: list[str]) -> None:
        """Count fields AuCaM had to fix in a report, by workflow type.

        Once per workflow and field: a remote backend builds the report afresh
        on every poll, so the same bad value would otherwise be counted again
        every policy cycle.
        """
        if not problems:
            return
        per_type = self._report_issues.setdefault(inst.workflow_type, {})
        for field_name in problems:
            if (inst.wf_id, field_name) in self._counted_report_issues:
                continue
            self._counted_report_issues.add((inst.wf_id, field_name))
            per_type[field_name] = per_type.get(field_name, 0) + 1

    def _goal_data_diagnosis(self, goal: Goal, obs: dict) -> str:
        """Why `goal` has no usable value, in terms a user can act on.

        Distinguishes a workflow that never reports the metric (the
        controller and the workflow disagree about its name) from one that
        reports it as something that is not a number.
        """
        metric = goal.metric
        if goal.count == 1 and goal.source in ("auto", "observation"):
            observed = obs.get(metric)
            if observed is not None:
                return f"observe() returned {_short_repr(observed)}, which is not a number"
            if goal.source == "observation":
                return f"observe() returned no {metric!r}"
        reported_by: set[str] = set()
        unusable: dict[str, str] = {}
        seen_types: set[str] = set()

        def _look(wf_type: str, metrics: dict, score: Any = None) -> None:
            seen_types.add(wf_type)
            value = metrics.get(metric) if metrics else None
            if value is None and metric == "score":
                value = score
            if value is None:
                return
            reported_by.add(wf_type)
            if _as_finite_float(value) is None:
                unusable[wf_type] = _short_repr(value)

        for inst in self._active.values():
            report = inst.last_report
            _look(
                inst.workflow_type,
                (getattr(report, "metrics", None) or {}) if report is not None else {},
                getattr(report, "score", None) if report is not None else None,
            )
        for result in self._history:
            _look(result.workflow_type, result.final_metrics or {}, result.final_score)

        if unusable:
            parts = ", ".join(f"{t} reported {v}" for t, v in sorted(unusable.items()))
            return f"{parts}, which is not a number"
        if not reported_by:
            types = ", ".join(sorted(seen_types)) or "any workflow"
            return f"no report from {types} contained {metric!r}"
        return (
            f"reported by {', '.join(sorted(reported_by))}, but no value reached "
            f"the goal's source ({goal.source})"
        )

    def _recorded_value(self, goal: Goal) -> float | None:
        """The best value recorded for `goal`'s metric among the workflow types
        it counts, or None if none of them recorded it."""
        if goal.workflows is None:
            found = [self._metric_range.get(goal.metric)]
        else:
            found = [self._metric_range_by_type.get(t, {}).get(goal.metric) for t in goal.workflows]
        best = [
            (rng[0] if goal.direction == "minimize" else rng[1]) for rng in found if rng is not None
        ]
        if not best:
            return None
        return min(best) if goal.direction == "minimize" else max(best)

    def _completed_for(self, goal: Goal) -> int:
        """Completed workflows of the types `goal` counts."""
        if goal.workflows is None:
            return self._completed
        return sum(self._type_totals.get(t, {}).get("completed", 0) for t in goal.workflows)

    @property
    def goals_unmet(self) -> list[str]:
        """Names of the goals not met when they were last checked."""
        if self._goals_unmet is None:  # never checked
            return [g.name for g in self._goals]
        return list(self._goals_unmet)

    def _count_goal_pending(self) -> bool:
        """The controller has a goal_type / goal_n and has not reached it.

        It is one more goal beside the Goals: the campaign waits for all.
        """
        ctrl = self.spec.controller
        own = vars(ctrl)
        if own.get("_goal_type") is None or own.get("_goal_n") is None:
            return False
        return not ctrl.is_goal_reached()

    def _declared_goals_met(self, obs: dict) -> bool:
        """The campaign has goals (Goals, goal_type / goal_n) and all are met."""
        own = vars(self.spec.controller)
        counts = own.get("_goal_type") is not None and own.get("_goal_n") is not None
        return (
            bool(self._goals or counts)
            and self._check_goals(obs)
            and not self._count_goal_pending()
        )

    def _check_goals(self, obs: dict) -> bool:
        """All goals are met (see _unmet_goals); True when there are none."""
        return not self._unmet_goals(obs)

    def _goal_state(self, goal: Goal, obs: dict) -> tuple[float | None, bool]:
        """The goal's value now, read as its `source` says, and whether it is met."""
        value = None
        # A goal with a count is about workflows, never the observation.
        if goal.count == 1 and goal.source in ("auto", "observation"):
            # Not a number: a built-in observation key such as "running"
            # holds a dict, and comparing that to the threshold would
            # raise inside the policy cycle.  Counts as no value.
            value = _as_finite_float(obs.get(goal.metric))
        if value is None and goal.source in ("auto", "recorded"):
            value = self._recorded_value(goal)
        if goal.count > 1:
            return value, self._goal_hits.get(_goal_key(goal), 0) >= goal.count
        return value, value is not None and goal.satisfied(value)

    def _unmet_goals(self, obs: dict) -> list[str]:
        """Names of the goals not met, each read as its `source` says (see Goal).

        Looks at every goal even once one is unmet, so that each goal whose
        metric has no usable value is reported, not only the first.
        """
        unmet: list[str] = []
        no_data: dict[str, str] = {}
        for goal in self._goals:
            value, met = self._goal_state(goal, obs)
            if met:
                continue
            unmet.append(goal.name)

            # The goal cannot be met while nothing usable arrives.  Wait for a
            # few completions first, of the types the goal counts: the first
            # workflows to finish may not be the ones that report the metric,
            # and warning then would be a false alarm.  The entry goes again
            # if a usable value does arrive.
            if value is None and self._completed_for(goal) >= self.GOAL_DATA_PATIENCE:
                why = self._goals_without_data.get(goal.metric)
                if why is None and goal.metric not in no_data:
                    why = self._goal_data_diagnosis(goal, obs)
                    logger.warning("[GOALS] %s: %s — this goal cannot be reached", goal.metric, why)
                no_data.setdefault(goal.metric, why or "")
        self._goals_without_data = no_data
        self._goals_unmet = unmet
        return list(unmet)

    # ── Shutdown ─────────────────────────────────────────────────────────────

    async def _shutdown(self, reason: str = "external") -> None:
        """Shut the campaign down and wait for it.

        The shutdown is a task of its own: a signal cancels whoever waits for
        it, not the shutdown, which still gives running workflows their grace
        period and writes the final checkpoint.  The first reason counts.
        """
        self._start_shutdown(reason)
        await asyncio.shield(self._shutdown_task)

    async def _shut_down(self, reason: str) -> None:
        self._done = True
        self._exit_reason = reason
        self._slot_event.set()  # wake scheduler so it exits promptly
        self._completion_event.set()  # and the policy loop, for the same reason

        for task in (self._refresh_task, self._slow_decide):
            if task is not None and not task.done():
                task.cancel()

        # Nothing launches once _done is set.  A campaign that ended on its own
        # has no use for its queue (LaunchRules may have pre-filled it); one that
        # was interrupted keeps it, and what it was running, for the restart.
        if reason in FINISHED_EXIT_REASONS:
            dropped = self._queue.clear()
            if dropped:
                logger.info(f"[CM] {self.name}: cleared {dropped} queued request(s) on shutdown")
        else:
            now = time.time()
            for inst in self._active.values():
                # Not one the controller or a limit was already ending, nor one
                # whose program has said it is done.
                if inst.cancel_mode is None and not _finished_itself(inst):
                    self._interrupted[inst.wf_id] = self._active_record(inst, now)

        timeout = self.spec.shutdown_timeout_s

        logger.info(f"[CM] {self.name}: graceful shutdown ({len(self._active)} active instances)")

        # Cancel every running workflow: gracefully where its type has a grace
        # period, at once otherwise.
        for inst in list(self._active.values()):
            if not inst.future.done() and inst.cancel_mode is None:
                if inst.adopted_at is not None and inst.wf_id in self._interrupted:
                    # The next run follows its program again, so it gets no CANCEL.
                    self._force_cancel(inst)
                else:
                    await self._cancel(inst)

        if self._active:
            # asyncio.wait() leaves what is still running to _force_cancel(), which
            # records it as forced; wait_for() would cancel it before that.
            await asyncio.wait({i.future for i in self._active.values()}, timeout=timeout)
            pending = [i for i in self._active.values() if not i.future.done()]
            if pending:
                # Grace periods longer than shutdown_timeout_s end here.
                for inst in pending:
                    self._force_cancel(inst)
                logger.warning(
                    f"[CM] {self.name}: {len(pending)} instance(s) did not exit within "
                    f"{timeout}s; cancelled"
                )
                await asyncio.wait({i.future for i in pending}, timeout=5.0)
            # asyncio schedules done-callbacks via call_soon; yield once so they
            # fire before _save_checkpoint() reads the counters they update.
            await asyncio.sleep(0)

        # The campaign stays open in the ledger until CampaignManager closes it
        # (after building the CampaignOutcome); running estimates are dropped.
        for wf_id in list(self._active):
            self._allocator.clear_in_flight(self.name, wf_id)

        # Final checkpoint — written synchronously so it's always on disk before
        # the summary log (which is the last thing the caller sees).  Marked
        # finished when the campaign ended on its own, so the next run with
        # this name starts fresh.
        self._save_checkpoint(finished=self._exit_reason in FINISHED_EXIT_REASONS)

        logger.info(
            f"[CM] Campaign {self.name} SUMMARY — "
            f"exit={self._exit_reason} "
            f"run={self._instances_run} "
            f"ok={self._completed} "
            f"cancelled={self._cancelled} "
            f"(stale={self._stale_cancels} "
            f"walltime={self._walltime_cancels} "
            f"budget={self._budget_cancels} "
            f"policy={self._policy_cancels}) "
            f"failed={self._failed} "
            f"cycles={self._policy_cycles} "
            f"controller_errors={self._controller_errors} "
            f"cycle_errors={self._cycle_errors} "
            f"hook_errors={sum(self._hook_errors.values())} "
            f"finish_errors={self._finish_errors} "
            f"unknown_dropped={self._unknown_dropped} "
            f"report_issues={self._report_issues or '{}'} "
            f"goals_without_data={sorted(self._goals_without_data) or '[]'} "
            f"failures={self._failure_examples or '{}'} "
            f"spent={self._allocator.spent(self.name)}"
        )

    def _start_shutdown(self, reason: str) -> None:
        """Shut down from code that cannot await it; run() waits for it."""
        self._stopping = True
        if self._shutdown_task is None:
            self._shutdown_task = asyncio.ensure_future(self._shut_down(reason))

    # Longest run() waits at the end for writes to the data backend.
    BACKEND_WRITES_TIMEOUT_S = 10.0

    def _write_in_background(self, write: Any) -> None:
        """Start a write to the data backend from code that cannot await it."""
        task = asyncio.ensure_future(write)
        self._backend_writes.add(task)
        task.add_done_callback(self._backend_write_done)

    def _backend_write_done(self, task: asyncio.Future) -> None:
        self._backend_writes.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.warning("[CM] a write to the data backend failed: %r", task.exception())

    async def _finish_backend_writes(self) -> None:
        """Wait for the writes still on their way.

        The caller may destroy the backend's store once run() has returned, and
        a late write would then reconnect to it.
        """
        if not self._backend_writes:
            return
        _, late = await asyncio.wait(
            set(self._backend_writes), timeout=self.BACKEND_WRITES_TIMEOUT_S
        )
        if late:
            logger.warning(
                "[CM] %s: %d write(s) to the data backend did not finish within %g s",
                self.name,
                len(late),
                self.BACKEND_WRITES_TIMEOUT_S,
            )
            for task in late:
                task.cancel()

    # ── Entry point ──────────────────────────────────────────────────────────

    def stop_listening(self) -> None:
        """End the telemetry subscription: the run is over, the telemetry may not be."""
        if self._subscription is not None:
            self._subscription.close()

    async def run(self) -> None:
        logger.info(f"[CM] Campaign {self.name}: starting")
        self._warn_limits_over_budget(self.spec.workflows)
        self._warn_floor_over_limit(self.spec.workflows)

        # Task-level accounting needs AsyncFlow telemetry (enable_telemetry=True).
        self._subscription = _asyncflow.subscribe(self._telemetry, self._on_task_event)
        self._tracking_tasks = self._subscription is not None

        # Attempt checkpoint recovery before any workflows are launched.
        restored = False
        ckpt_path = self._checkpoint_path()
        if ckpt_path is not None:
            ckpt = read_checkpoint(ckpt_path)
            if ckpt is not None and ckpt.finished:
                # A new run: fresh queue, counters, spending and goals; what
                # the last run learned only if the spec says the runs are
                # related.
                learned = self.spec.learn_from_last_run
                if learned:
                    self._restore_learned(ckpt)
                kept = archive_checkpoint(ckpt_path, "finished")
                logger.info(
                    "[CM] %s: the last run finished (%s) — starting a new run %s; "
                    "its checkpoint is now %s",
                    self.name,
                    ckpt.exit_reason,
                    "with what it learned" if learned else "from scratch",
                    kept,
                )
                ckpt = None
            elif ckpt is not None and ckpt.version > CHECKPOINT_VERSION:
                kept = archive_checkpoint(ckpt_path, f"v{ckpt.version}")
                logger.warning(
                    "[CM] %s: checkpoint version %s is newer than this AuCaM reads (%s) — "
                    "starting fresh; it is now %s",
                    self.name,
                    ckpt.version,
                    CHECKPOINT_VERSION,
                    kept,
                )
                ckpt = None
            elif ckpt is None and ckpt_path.exists():
                # It is there but cannot be read.  Kept, because the new run
                # would overwrite the only record of what was spent.
                kept = archive_checkpoint(ckpt_path, "unreadable")
                logger.error(
                    "[CM] %s: the checkpoint cannot be read — starting from scratch, with "
                    "nothing spent; it is now %s",
                    self.name,
                    kept,
                )
            if ckpt is not None:
                self._restore_from_checkpoint(ckpt)
                restored = True

        # Initial requests — not after a restore: the restored queue and the
        # re-queued running workflows already stand for them.
        now = time.time()
        for wfc in [] if restored else self.spec.workflows:
            if wfc.launch_on_start and wfc.name in self._dep_satisfied:
                self.enqueue(
                    LaunchRequest(
                        workflow_type=wfc.name,
                        priority=LaunchPriority.NORMAL,
                        enqueued_at=now,
                        context={},
                        requester="cm:init",
                    )
                )

        sched_task = asyncio.create_task(self._scheduler_loop(), name=f"sched-{self.name}")
        policy_task = asyncio.create_task(self._policy_loop(), name=f"policy-{self.name}")

        reason = "external"
        try:
            await asyncio.gather(sched_task, policy_task)
        except asyncio.CancelledError:
            # CampaignManager cancels the campaign on SIGTERM / SIGINT: shut it
            # down gracefully (cancel workflows, wait up to shutdown_timeout_s,
            # final checkpoint, summary) before the cancellation propagates.
            reason = "signal"
            raise
        finally:
            sched_task.cancel()
            policy_task.cancel()
            # A signal can come at any point from here on, and more than once.
            # The shutdown takes shutdown_timeout_s at most, so it is finished
            # either way.  If one was under way, it keeps its reason: a campaign
            # that had reached its goal is finished, not interrupted.
            stopped = await _finish_despite_cancel(
                asyncio.gather(sched_task, policy_task, return_exceptions=True)
            )
            self._start_shutdown(reason)
            stopped |= await _finish_despite_cancel(self._shutdown_task)
            await self._finish_backend_writes()
            if stopped:
                raise asyncio.CancelledError

    def _warn_limits_over_budget(self, workflows: list[WorkflowConfig]) -> None:
        """Warn about a workflow type whose starting spending limit is more than
        the whole campaign may spend.

        A running workflow's limit is held against what is left of the
        campaign's, so such a run does not fit even in a fresh campaign: unless
        the scheduling policy sizes it down, it is never launched and the
        campaign soon ends with exit_reason "spending_limit".
        """
        budget = self.spec.budget.spending or {}
        for wfc in workflows:
            for key, limit in sorted((wfc.spending_limit or {}).items()):
                total = budget.get(key)
                if limit is None or not total or total <= 0 or float(limit) <= float(total):
                    continue
                logger.warning(
                    "[CM] %s: workflow type %r has spending_limit[%s]=%.4g, more than the "
                    "campaign's whole budget.spending[%s]=%.4g — a run holds its limit "
                    "against the campaign's, so it may never start; raise the budget or "
                    "lower the limit",
                    self.name,
                    wfc.name,
                    key,
                    float(limit),
                    key,
                    float(total),
                )

    def _warn_floor_over_limit(self, workflows: list[WorkflowConfig]) -> None:
        """Warn about a workflow type whose budget_floor is above its own limit.

        The default amount a run of that type is given is below the floor, so
        every request sized from it is dropped before it starts, and nothing is
        ever learned that could raise it.  The type can still run where the
        controller names a spending limit of its own at or above the floor,
        which is why this is a warning and not an error.
        """
        for wfc in workflows:
            for key, floor in sorted((wfc.budget_floor or {}).items()):
                limit = (wfc.spending_limit or {}).get(key)
                if floor is None or limit is None or float(floor) <= float(limit):
                    continue
                logger.warning(
                    "[CM] %s: workflow type %r has budget_floor[%s]=%.4g, more than its own "
                    "spending_limit[%s]=%.4g — a run sized from the type is dropped before it "
                    "starts, so it launches only where a request names at least the floor; "
                    "lower the floor or raise the limit",
                    self.name,
                    wfc.name,
                    key,
                    float(floor),
                    key,
                    float(limit),
                )

    @property
    def exit_reason(self) -> str:
        """Why the campaign ended (goals_satisfied, controller_terminate, ...)."""
        return self._exit_reason

    @property
    def budget_cancels(self) -> int:
        """Runs AuCaM cancelled for spending past their own spending limit."""
        return self._budget_cancels

    @property
    def controller_errors(self) -> int:
        """Policy cycles where decide() or observe() failed or timed out."""
        return self._controller_errors

    @property
    def unfit_dropped(self) -> int:
        """Launch requests dropped because their allocation did not fit."""
        return self._unfit_dropped

    @property
    def quarantined(self) -> dict[str, str]:
        """Workflow types set aside after failing without producing anything."""
        return dict(self._quarantined)

    @property
    def uncharged(self) -> dict[str, list[str]]:
        """What AuCaM could not charge completed workflows for: type -> dimensions."""
        return {t: list(keys) for t, keys in self._uncharged_types.items()}

    @property
    def stranded(self) -> dict[str, str]:
        """Types that could never run: every source of their dependency is set aside."""
        return dict(self._stranded)

    @property
    def quarantine_dropped(self) -> int:
        """Launch requests dropped because their workflow type was set aside."""
        return self._quarantine_dropped

    @property
    def report_issues(self) -> dict[str, dict[str, int]]:
        """Reported values dropped or replaced: workflow type -> field -> count."""
        return {t: dict(fields) for t, fields in self._report_issues.items()}

    @property
    def goals_without_data(self) -> dict[str, str]:
        """Goal metric -> why it never had a usable value."""
        return dict(self._goals_without_data)

    @property
    def failure_examples(self) -> dict[str, str]:
        """Workflow type -> the first failure's error, one line."""
        return dict(self._failure_examples)

    @property
    def stop_reasons(self) -> dict[str, dict[str, int]]:
        """Why the controller stopped workflows: workflow type -> reason -> count."""
        return {t: dict(reasons) for t, reasons in self._stop_reasons.items()}
