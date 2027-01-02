"""Everything AuCaM asks of the engine it is given, in one place.

AuCaM does not import an engine package.  It needs an object that can register a
callable as one unit of work (``block``) and declare a task on a named backend
(``function_task``); telemetry, shutdown state and the event log are read when
they are there and done without when they are not.  This module is that surface:
the calls, and the names the engine gives its events, tags and files.  Porting to
another engine means reimplementing this file and nothing else.
AsyncFlow is the engine AuCaM runs on, and the notes below are about it.

Everything here goes through public API except reading the raw event log,
for which radical.asyncflow and rhapsody offer no accessor: ``TelemetryReader``
serves OTel metrics and traces, not the events AuCaM charges from.  That one
use is marked below; if rhapsody adds a public accessor, this module is the
only place to change.

Each accessor degrades to "no telemetry" rather than raising, so a release
that moves something underneath leaves campaigns running, uncharged by task
rather than stopped.  Checked against radical.asyncflow 0.7–0.8 / rhapsody 0.7–0.8.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_warned: set[str] = set()

# The engine's telemetry events, by ``event_type``.  AuCaM reads them, and emits
# the started and end events for its own workflows.
TASK_CREATED = "TaskCreated"
TASK_STARTED = "TaskStarted"
TASK_COMPLETED = "TaskCompleted"
TASK_FAILED = "TaskFailed"
TASK_CANCELED = "TaskCanceled"
TASK_END_EVENTS = (TASK_COMPLETED, TASK_FAILED, TASK_CANCELED, "TaskCancelled")
RESOURCE_UPDATE = "ResourceUpdate"

# AuCaM's state of a task (_CampaignInstance._TASK_STATES) after each event.
# AsyncFlow emits TaskResolved at once for a task without dependencies.
TASK_STATE_OF = {
    TASK_CREATED: "blocked",
    "TaskQueued": "waiting",
    "asyncflow.TaskResolved": "waiting",
    "TaskSubmitted": "submitted",
    TASK_STARTED: "running",
}

# The event attribute naming the workflow, or the block, a task belongs to.
_WORKFLOW_TAG = "asyncflow.workflow_id"

#: What an engine must provide for AuCaM to run anything on it at all.
REQUIRED = ("block", "function_task")


def start_unit(
    flow: Any, fn: Callable[..., Awaitable[Any]], workflow_id: str, kwargs: dict[str, Any]
) -> Any:
    """Start ``fn(**kwargs)`` as one unit of work and return its asyncio future.

    The whole of a workflow is this one unit, which is what lets AuCaM follow,
    cancel and charge it as a whole.  ``workflow_id`` is the tag the engine puts
    on the unit's events.
    """
    return flow.block(fn)(workflow_id=workflow_id, **kwargs)


def unit_tag(future: Any) -> str | None:
    """The engine's own id of a unit, which tags the tasks started inside it.

    AsyncFlow sets it before it runs the unit, so it is there once the unit's
    function has been called.  None: the engine has no such id.
    """
    return (getattr(future, "block", None) or {}).get("uid")


def is_unit(task_id: Any) -> bool:
    """True if an event's ``task_id`` is a unit (a block), not a task."""
    return str(task_id).startswith("block.")


def event_tag(event: Any) -> str | None:
    """The workflow, or the unit, an event belongs to; None if it names none."""
    return (getattr(event, "attributes", None) or {}).get(_WORKFLOW_TAG)


def event_loop(flow: Any) -> Any:
    """The event loop the engine belongs to, or None if it does not say."""
    return getattr(flow, "loop", None)


async def start_telemetry(flow: Any, checkpoint_path: Any, poll_interval_s: float) -> Any:
    """Start the engine's telemetry and return its manager, or None.

    Returned rather than read back off the engine, so nothing here depends on
    where the engine keeps it.  A failure to start is not fatal: the campaign
    runs without task counts.
    """
    start = getattr(flow, "start_telemetry", None)
    if start is None:
        _missing("start_telemetry")
        return None
    before = telemetry(flow)
    try:
        return await start(checkpoint_path=checkpoint_path, resource_poll_interval=poll_interval_s)
    except Exception as exc:
        logger.warning(
            "[ASYNCFLOW] telemetry did not start (%s: %s); the campaign runs without it",
            type(exc).__name__,
            exc,
            exc_info=True,
        )
        # The engine keeps its manager before starting it.  Left there, the next
        # run would take it for telemetry the driver had started.
        if telemetry(flow) is not before and hasattr(flow, "_telemetry"):
            flow._telemetry = before
        return None


def _missing(what: str) -> None:
    if what not in _warned:
        _warned.add(what)
        logger.debug("[ASYNCFLOW] %s not available in this radical.asyncflow", what)


def check_engine(flow: Any) -> None:
    """Raise TypeError unless ``flow`` offers what AuCaM runs workflows through."""
    missing = [a for a in REQUIRED if not callable(getattr(flow, a, None))]
    if missing:
        raise TypeError(
            f"CampaignManager needs an engine with {' and '.join(REQUIRED)}; "
            f"{type(flow).__name__} has no {' or '.join(missing)}. With AsyncFlow: "
            "flow = await WorkflowEngine.create(backend=[...]); CampaignManager(flow)"
        )


def is_shut_down(flow: Any) -> bool:
    """True once the engine's shutdown has begun: nothing runs on it any more."""
    down = getattr(flow, "is_shutting_down", None)  # radical.asyncflow >= 0.8
    if down is None:
        event = getattr(flow, "_shutdown_event", None)
        down = event is not None and event.is_set()
    return down is True


def backend_problems(flow: Any, names: list[str]) -> list[str]:
    """One message for each of ``names`` that is not a backend of the engine.

    The engine has no accessor for its backends, but refuses to make a
    decorator for one it does not have; making one registers nothing.
    """
    problems = []
    for name in names:
        try:
            flow.function_task(backend=name)
        except ValueError as exc:
            problems.append(str(exc))
    return problems


def telemetry(flow: Any) -> Any:
    """The telemetry manager the engine is emitting into, or None.

    The driver owns the engine, so it owns its telemetry too: AuCaM reads this
    rather than starting its own over the top of it.
    """
    return getattr(flow, "telemetry", None)


class Subscription:
    """Passes telemetry events on until it is closed.

    The telemetry has no way to unsubscribe and outlives the campaign on an
    engine that runs several.  It keeps this small object, not the campaign.
    """

    def __init__(self, callback: Callable[[Any], None]) -> None:
        self._callback: Callable[[Any], None] | None = callback

    def __call__(self, event: Any) -> None:
        if self._callback is not None:
            self._callback(event)

    def close(self) -> None:
        self._callback = None


def subscribe(tel: Any, callback: Callable[[Any], None]) -> Subscription | None:
    """Have ``callback`` called with every telemetry event; None if it cannot be."""
    if tel is None or not hasattr(tel, "subscribe"):
        return None
    subscription = Subscription(callback)
    tel.subscribe(subscription)
    return subscription


async def stop_telemetry(tel: Any) -> None:
    """Stop the telemetry that start_telemetry() returned."""
    await tel.stop()


def telemetry_files(directory: Any, session: str) -> list[Path]:
    """The event files a telemetry session wrote to ``directory``."""
    return list(Path(directory).glob(f"{session}.*.telemetry.jsonl"))


def session_id(tel: Any) -> str | None:
    """The telemetry session's id, or None."""
    if tel is None:
        return None
    try:
        return tel.session_id
    except Exception:
        _missing("TelemetryManager.session_id")
        return None


def event_log(tel: Any) -> list:
    """The telemetry's in-memory event list (newest last); empty if unavailable.

    The one private read left (see the module docstring): rhapsody keeps the
    raw events in ``TelemetryManager._event_log`` and exposes no accessor for
    them.  AuCaM needs the events themselves, not the OTel spans, because it
    charges from the resources an event carries.
    """
    log = getattr(tel, "_event_log", None) if tel is not None else None
    if log is None:
        if tel is not None:
            _missing("TelemetryManager._event_log")
        return []
    return log


def emit(
    flow: Any,
    tel: Any,
    event_type: str,
    *,
    task_id: str,
    workflow_id: str | None = None,
    **fields: Any,
) -> None:
    """Emit one of AuCaM's own lifecycle events; nothing if it cannot.

    ``WorkflowEngine._emit`` would do this, but it is private; building the
    event here costs only the fields it would have filled in -- a fresh id,
    the times, the session, which backend the work went to, and the workflow
    id, which rhapsody's events carry as an attribute rather than a field.
    """
    if tel is None:
        return
    if workflow_id is not None:
        fields.setdefault("attributes", {})[_WORKFLOW_TAG] = workflow_id
    sid = session_id(tel)
    if sid is None:
        return
    try:
        from rhapsody import telemetry as rtel

        cls = getattr(rtel, event_type)
    except Exception:
        _missing(f"rhapsody.telemetry.{event_type}")
        return
    now = time.time()
    try:
        tel.emit(
            cls(
                event_id=str(uuid.uuid4()),
                event_time=fields.pop("event_time", now),
                emit_time=now,
                session_id=sid,
                backend=_backend_name(flow),
                task_id=task_id,
                **fields,
            )
        )
    except Exception:
        _missing(f"emitting {event_type}")


def _backend_name(flow: Any) -> str:
    """The default backend's name, the same string the engine keys it by."""
    try:
        backend = flow.backend
    except Exception:
        return ""
    if backend is None:
        return ""
    return getattr(backend, "name", None) or type(backend).__name__
