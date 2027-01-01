"""Helpers of campaign.py: module-level functions and the per-workflow state."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import Mapping
from contextlib import suppress
from typing import Any

from . import _asyncflow
from .checkpoint import (
    QueuedRequestRecord,
)
from .controller import Goal
from .data_backend import _json_default
from .spec import accepts_keyword
from .types import (
    CHARGEABLE_RESOURCES,
    CampaignDecision,
    LaunchPriority,
    LaunchRequest,
    _as_finite_float,
)

# The campaign modules all log as "<package>.campaign".
logger = logging.getLogger(f"{__package__}.campaign")


class _DecideTimeoutError(Exception):
    """decide() did not return within spec.decide_timeout_s."""


def _charge_rate(
    resources: dict[str, float], cost_rate: dict[str, float] | None = None
) -> dict[str, float]:
    """What a workflow costs per hour of run time, per budget dimension.

    Used when the workflow reported nothing of its own.  The rate comes from
    ``resources`` -- the allocation it was given -- at one unit per hour
    (cpus → cpu_hours, gpus → gpu_hours).  A declared ``cost_rate`` overrides
    that, for a rate that is not one for one or a dimension that is not
    hardware; ``resources`` still says what the workflow may use.  Empty means
    the workflow cannot be charged this way at all.

    A declared ``cost_rate`` is a rate per hour of run time, whatever the
    allocation, and is never learned or corrected; a rate derived from
    ``resources`` rises with them as the type's peak use is learned.  Either way
    it is a declaration, not a measurement, which is why a campaign that needs
    accurate spending has its workflows report their own.
    """
    if cost_rate:
        return {k: float(v) for k, v in cost_rate.items() if float(v) > 0}
    rate = {}
    for res, dim in CHARGEABLE_RESOURCES.items():
        if float(resources.get(res, 0) or 0) > 0:
            rate[dim] = float(resources[res])
    return rate


def _node_utilization(nodes: dict, gpus: bool) -> float | None:
    """Mean CPU use over the nodes, 0–1; with ``gpus``, the busier of CPU and GPU.

    None without node readings (telemetry off, or local runs).
    """
    if not nodes:
        return None
    vals = list(nodes.values())
    util = sum(float(getattr(n, "cpu_percent", 0.0) or 0.0) for n in vals) / len(vals)
    if gpus:
        gpu = sum(float(getattr(n, "gpu_percent", 0.0) or 0.0) for n in vals) / len(vals)
        util = max(util, gpu)
    return min(1.0, max(0.0, util / 100.0))


def _retrieve(task: asyncio.Future) -> None:
    """Done-callback: mark a background task's exception as seen (no warning at exit)."""
    if not task.cancelled():
        task.exception()


def _call_in_thread(fn, *args) -> asyncio.Future:
    """Run fn(*args) in a daemon thread; return an asyncio future for its result.

    A daemon thread, not the loop's executor, so a decide() that never returns
    cannot keep the campaign (or the interpreter) from exiting.
    """
    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()

    def _set(value, exc) -> None:
        if fut.done():
            return
        if exc is not None:
            fut.set_exception(exc)
        else:
            fut.set_result(value)

    def _run() -> None:
        try:
            value, exc = fn(*args), None
        except StopIteration as e:
            # A Future refuses StopIteration ("interacts badly with
            # generators"), which would hide the controller's own fault behind
            # a RuntimeError from the plumbing.  A bare next() on an empty
            # iterator is the usual way in.
            value, exc = None, RuntimeError(f"{type(e).__name__} from the call: {e}")
        except BaseException as e:  # noqa: BLE001 — handed to the awaiting coroutine
            value, exc = None, e
        with suppress(RuntimeError):  # the loop may already be closed
            loop.call_soon_threadsafe(_set, value, exc)

    # A result nobody awaits (the call timed out) must not log "never retrieved".
    fut.add_done_callback(lambda f: f.cancelled() or f.exception())
    threading.Thread(target=_run, daemon=True, name="aucam-decide").start()
    return fut


def _correlate_events(
    wf_id: str,
    wall_s: float,
    events: Any,
    node_id: str | None = None,
) -> dict:
    """Scan an event stream for wf_id's TaskStarted/Completed window and average ResourceUpdates.

    Works with both dict events (JSONL) and attribute-based asyncflow event objects
    (converted to dicts by the caller).  Returns {} when no data is found.

    node_id must be passed explicitly (from final_metrics["node_id"]) — TaskStarted
    events carry node_id=null so it cannot be derived from the event stream.
    With it, only that node's samples count; without it, every node's do.

    This is an observation only.  A node's percentage does not say how many
    cores a workflow used, so nothing is charged from it.
    """
    start_t = end_t = None
    resource_updates: list[dict] = []

    for ev in events:
        etype = ev.get("event_type")
        et = ev.get("event_time")
        if et is None:
            continue
        if etype == _asyncflow.TASK_STARTED:
            if ev.get("task_id") == wf_id:
                start_t = et
        elif etype in _asyncflow.TASK_END_EVENTS:
            if ev.get("task_id") == wf_id:
                end_t = et
        elif etype == _asyncflow.RESOURCE_UPDATE:
            resource_updates.append(ev)

    if start_t is None:
        return {}

    end_t = end_t or (start_t + wall_s)
    window = [ru for ru in resource_updates if start_t <= ru["event_time"] <= end_t]

    if node_id:
        # Only its own node: averaging in the others would describe the machine,
        # not the workflow.  Short names, since one side may give the full one.
        # A sample that names no node is kept: nothing says it is another's.
        own = str(node_id).split(".")[0]
        window = [
            ru for ru in window if not ru.get("node_id") or ru["node_id"].split(".")[0] == own
        ]

    if not window:
        return {}

    cpu_vals = [ru.get("cpu_percent") or 0.0 for ru in window]
    mem_vals = [ru.get("memory_percent") or 0.0 for ru in window]
    dur = end_t - start_t

    # The nodes these samples come from, else the one the workflow named.
    wf_nodes = {ru["node_id"] for ru in window if ru.get("node_id")}
    if not wf_nodes and node_id:
        wf_nodes = {node_id}

    return {
        "start_time": start_t,
        "end_time": end_t,
        "duration_s": dur,
        "cpu_percent_avg": sum(cpu_vals) / len(cpu_vals),
        "cpu_percent_peak": max(cpu_vals),
        "memory_percent_avg": sum(mem_vals) / len(mem_vals),
        "memory_percent_peak": max(mem_vals),
        "n_samples": len(window),
        "nodes": list(wf_nodes),
        "source": "telemetry_jsonl",
    }


def _wants_reporter(fn: Any) -> bool:
    """Return True if fn accepts a 'reporter' keyword argument (any position)."""
    return accepts_keyword(fn, "reporter")


def _wants_context(fn: Any) -> bool:
    """Return True if fn accepts a 'context' keyword argument."""
    return accepts_keyword(fn, "context")


def _jsonable(value: Any, what: str) -> Any:
    """``value`` if it can go into the JSON checkpoint, else None (with a warning)."""
    if value is None:
        return None
    try:
        json.dumps(value)
    except (TypeError, ValueError) as exc:
        logger.warning("[CKPT] the %s state is not JSON-serializable (%s); not saved", what, exc)
        return None
    return value


_context_warned: set[tuple[str, str, str]] = set()


def _saved_context(req: LaunchRequest) -> dict:
    """The request's context as a checkpoint can hold it.

    NumPy values are converted, as in a report.  An entry that is not JSON (a
    Path, a function) is left out, with one warning per workflow type and entry:
    it must not cost the campaign its checkpoint.
    """
    saved = {}
    for key, value in (req.context or {}).items():
        try:
            saved.update(json.loads(json.dumps({key: value}, default=_json_default)))
        except (TypeError, ValueError, RecursionError) as exc:
            seen = (req.campaign_name, req.workflow_type, str(key))
            if seen not in _context_warned:
                _context_warned.add(seen)
                logger.warning(
                    "[CKPT] context[%r] of a request for %r is not JSON-serializable (%s); it is "
                    "not in the checkpoint, so a restarted workflow does not get it",
                    key,
                    req.workflow_type,
                    exc,
                )
    return saved


def _saved_state(obj: Any, what: str) -> Any:
    """What ``obj.state()`` returns, or None if it raises or is not JSON."""
    state = getattr(obj, "state", None)
    if state is None:
        return None
    try:
        value = state()
    except Exception:
        logger.warning("[CKPT] state() of the %s raised; not saved", what, exc_info=True)
        return None
    return _jsonable(value, what)


def _request_problem(req: Any) -> str | None:
    """Why ``req`` cannot be launched as it is, or None.  Sets a missing context to {}."""
    if not isinstance(req, LaunchRequest):
        return f"expected a LaunchRequest, got {type(req).__name__}"
    if not isinstance(req.workflow_type, str):
        return f"workflow_type is {_short_repr(req.workflow_type)}, not a name"
    try:
        req.priority = LaunchPriority(req.priority)
    except ValueError:
        return f"unknown priority {_short_repr(req.priority)}"
    if _as_finite_float(req.enqueued_at) is None:
        return f"enqueued_at is {_short_repr(req.enqueued_at)}, not a time"
    if req.context is None:
        req.context = {}
    if not isinstance(req.context, Mapping):
        return f"context is {_short_repr(req.context)}, not a dict"
    for name in ("spending_limit", "resources"):
        amounts = getattr(req, name)
        if amounts is None:
            continue
        if not isinstance(amounts, Mapping):
            return f"{name} is {_short_repr(amounts)}, not a dict"
        for key, value in amounts.items():
            try:
                if value is not None:
                    float(value)
            except (TypeError, ValueError, OverflowError):
                return f"{name}[{key!r}] is {_short_repr(value)}, not a number"
    return None


def _request_record(req: LaunchRequest) -> QueuedRequestRecord:
    """A LaunchRequest as a checkpoint record."""
    return QueuedRequestRecord(
        workflow_type=req.workflow_type,
        priority=req.priority.value,
        enqueued_at=req.enqueued_at,
        context=_saved_context(req),
        requester=req.requester,
        spending_limit=dict(req.spending_limit) if req.spending_limit is not None else None,
        resources=dict(req.resources) if req.resources is not None else None,
        exact=req.exact,
    )


def _request_from_record(rec: QueuedRequestRecord) -> LaunchRequest:
    """Rebuild a LaunchRequest from its checkpoint record."""
    try:
        priority = LaunchPriority(rec.priority)
    except ValueError:
        priority = LaunchPriority.NORMAL
    return LaunchRequest(
        workflow_type=rec.workflow_type,
        priority=priority,
        enqueued_at=rec.enqueued_at,
        context=rec.context,
        requester=rec.requester,
        spending_limit=rec.spending_limit,
        resources=rec.resources,
        exact=rec.exact,
    )


class _WorkflowInstance:
    __slots__ = (
        "wf_id",
        "workflow_type",
        "future",
        "started_at",
        "events_from",
        "charge_rate",
        "last_report",
        "metric_best",
        "request",
        "spending_limit",
        "over_budget",
        "over_key",
        "cancel_counted",
        "resources",
        "peak_use",
        "reported_spend",
        "cancel_mode",
        "signal_sent",
        "cancel_handle",
        "adopted_at",
        "launched_mono",
        "block_start_mono",
        "run_start_mono",
        "run_start_known",
        "awaits_real_start",
        "paused",
        "pauses",
        "resumed_at",
        "unsent_signal",
        "finish",
        "reason",
    )

    def __init__(
        self,
        wf_id: str,
        workflow_type: str,
        future: asyncio.Future,
        started_at: float,
        request: LaunchRequest,
        spending_limit: dict[str, float] | None = None,
        resources: dict[str, float] | None = None,
        cost_rate: dict[str, float] | None = None,
    ) -> None:
        self.wf_id = wf_id
        self.workflow_type = workflow_type
        self.future = future
        self.started_at = started_at
        self.events_from = 0  # length of the telemetry's event log at its launch
        self.request = request
        self.last_report: Any = None
        # This workflow's own [min, max] per metric over all of its reports.
        self.metric_best: dict[str, list[float]] = {}
        # Per-run spending limit; over_budget is set when AuCaM cancels the run
        # for spending past it.
        self.spending_limit: dict[str, float] = dict(spending_limit or {})
        self.over_budget = False
        self.over_key: str | None = None  # in which dimension
        # Which cancellation counter this workflow's auto-cancel bumped, so
        # that a cancellation decided but never carried out can be given back
        # (T2).
        self.cancel_counted: str | None = None
        # Resources the run may use at once.  AuCaM passes them to the workflow
        # and uses them as a fallback charge rate; it does not police them --
        # the engine's backend decides what its nodes can hold.
        self.resources: dict[str, float] = dict(resources or {})
        # What this workflow costs per hour of run time, per budget dimension:
        # charged × run time when nothing better is measured (method C).  The
        # type's declared cost_rate if it has one, else derived from resources.
        self.charge_rate = _charge_rate(self.resources, cost_rate)
        # Most CPUs / GPUs seen in use at once (task telemetry or reports).
        self.peak_use: dict[str, float] = {}
        # The last usable amount the workflow reported, per dimension.  Used
        # for a dimension that cannot be estimated (no charge rate): a broken
        # value in a later report would otherwise charge nothing for it.
        self.reported_spend: dict[str, float] = {}
        # None until a cancel starts; "graceful" once CANCEL was sent and
        # the grace period runs, "forced" once AuCaM cancelled the block.
        self.cancel_mode: str | None = None
        # Whether a CANCEL signal was written to the data backend for this
        # workflow.  cancel_mode does not answer that on its own: a graceful
        # cancel that runs out of grace is overwritten with "forced", and the
        # signal still has to be cleared.
        self.signal_sent: bool = False
        self.cancel_handle: asyncio.TimerHandle | None = None
        # Set when a restarted AuCaM adopted this workflow, whose program is
        # still running (WorkflowConfig.survives_restart; it has no task handle; it ends on its "done" report).
        self.adopted_at: float | None = None
        # Durations use the monotonic clock; started_at stays wall-clock
        # time for checkpoints and for comparing with reports' emitted_at.
        self.launched_mono = time.monotonic() - max(0.0, time.time() - started_at)
        # When the block began, and when the work itself began running.
        # The run clock starts at the launch, so a workflow sitting in the
        # backend's queue is charged (too much) rather than nothing, and can
        # never outrun max_wall_time_s or its spending limit while it waits.
        # The first real evidence of the start -- a TaskStarted event, or the
        # time its first report was emitted -- then corrects it, once.
        self.block_start_mono: float | None = None
        self.run_start_mono: float | None = None
        self.run_start_known = False
        # PAUSE was sent and RESUME not yet; when RESUME was sent; and a PAUSE
        # or RESUME the data backend did not take, sent again next cycle.
        self.paused = False
        self.pauses = 0  # how many times it was paused
        self.resumed_at: float | None = None
        self.unsent_signal: CampaignDecision | None = None
        # Ended by the controller with FINISH (counted as completed), and why.
        self.finish = False
        self.reason: str | None = None
        # The type limits how long its tasks may wait to start
        # (max_start_wait_s): its block starting is then not evidence that its
        # work did.
        self.awaits_real_start = False

    def quiet_since(self, emitted_at: float) -> float:
        """Since when it has not reported, though it could: a pause does not count."""
        return max(emitted_at, self.resumed_at or 0.0)

    def launch_seconds(self) -> float:
        """Seconds since AuCaM launched it (WorkflowResult.wall_time_s)."""
        return max(0.0, time.monotonic() - self.launched_mono)

    def mark_block_started(self) -> None:
        if self.block_start_mono is None:
            self.block_start_mono = time.monotonic()
        if self.awaits_real_start:
            self.mark_running()  # an estimate, until its task says otherwise
        else:
            self.mark_running(time.time(), source="its block")

    def mark_running(self, at_wall: float | None = None, source: str = "") -> None:
        """It runs (since wall-clock time ``at_wall``, if that is known).

        Without ``at_wall`` this only starts the clock, and only if nothing
        has started it yet: an estimate, charging from the launch.  With
        ``at_wall`` it is evidence of the real start, which replaces that
        estimate once -- later reports are not evidence of a start, and a
        correction is never applied twice.  ``at_wall`` is clamped into the
        window between the launch and now, so a workflow's own clock being
        off cannot move its start outside its run.  ``source`` names what
        said so, for the log.
        """
        known = isinstance(at_wall, (int, float)) and not isinstance(at_wall, bool)
        if self.run_start_known or (self.run_start_mono is not None and not known):
            return
        waited = self.launch_seconds()
        ago = waited
        if known:
            ago = min(max(0.0, time.time() - at_wall), ago)
            self.run_start_known = True
        self.run_start_mono = time.monotonic() - ago
        if not known:
            return
        # What the correction is worth: a workflow still queued can only be
        # charged from its launch, so this is the wait that drops out.
        queued = waited - ago
        where = source or "its task"
        if queued >= 1.0:
            logger.info(
                f"[WORKFLOW-{self.wf_id}] started {queued:.1f}s after it was launched"
                f" ({where}) — that wait is not charged"
            )
        else:
            logger.debug(
                f"[WORKFLOW-{self.wf_id}] started {queued:.1f}s after it was launched ({where})"
            )

    def run_seconds(self) -> float:
        """Seconds it has been running: what resources × time is charged for.

        The clock starts at the launch and a first report or task event
        corrects it (see ``mark_running``), so this is never 0 for a workflow
        that is running, and there is nothing left for a caller to ask for at
        the end.  If nothing started it at all -- a checkpoint from an older
        AuCaM, say -- it falls back to the block, then to the launch, so
        nothing that ran goes uncharged.
        """
        now = time.monotonic()
        start = self.run_start_mono
        if start is None:
            start = (
                self.block_start_mono if self.block_start_mono is not None else self.launched_mono
            )
        return max(0.0, now - start)


def _short_repr(value: Any, limit: int = 80) -> str:
    """repr(value), cut to fit a log line."""
    text = repr(value)
    return text if len(text) <= limit else f"{text[:limit]}…"


def _reported_amount(value: Any) -> float | None:
    """A spending amount a workflow reported, or None if it is not one.

    Numbers and numeric strings count; NaN, infinities, negatives, booleans
    and anything else do not (a report comes from workflow code, and a bad
    value must neither crash AuCaM nor lower what it charges).
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return None
    number = _as_finite_float(value)
    return number if number is not None and number >= 0 else None


def _fold_report(_inst: _WorkflowInstance, report: Any) -> None:
    """Widen `_inst`'s own [min, max] per metric by one of its reports.

    The report score is recorded as "score"; a workflow metric of that name
    does not displace it.
    """
    values = dict(getattr(report, "metrics", None) or {})
    score = getattr(report, "score", None)
    if _as_finite_float(score) is None:
        values.setdefault("score", score)
    else:
        values["score"] = score
    for key, value in values.items():
        number = _as_finite_float(value)
        if number is None:
            continue
        rng = _inst.metric_best.get(key)
        if rng is None:
            _inst.metric_best[str(key)] = [number, number]
        else:
            rng[0], rng[1] = min(rng[0], number), max(rng[1], number)


def _goal_key(goal: Goal) -> str:
    """A goal's identity for counting: a goal that changes counts afresh."""
    types = ",".join(goal.workflows) if goal.workflows else ""
    return f"{goal.name}|{goal.metric}|{goal.threshold}|{goal.direction}|{types}"
