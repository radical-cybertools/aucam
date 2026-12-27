"""Everything AuCaM asks of the engine it is given, in one place.

AuCaM does not import an engine package.  It needs an object that can register a
callable as one unit of work (``block``) and declare a task on a named backend
(``function_task``); telemetry, shutdown state and the event log are read when
they are there and done without when they are not.  This module is that surface,
so porting to another engine means reimplementing this file and nothing else.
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
from typing import Any

logger = logging.getLogger(__name__)
_warned: set[str] = set()

# The AuCaM workflow lifecycle, as rhapsody's own event types.
_EVENTS = ("TaskStarted", "TaskCompleted", "TaskFailed", "TaskCanceled")


#: What an engine must provide for AuCaM to run anything on it at all.
REQUIRED = ("block", "function_task")


def as_block(flow: Any, fn: Any) -> Any:
    """Register ``fn`` as one unit of work and return the callable that starts it.

    The whole of a workflow is this one unit, which is what lets AuCaM follow,
    cancel and charge it as a whole.
    """
    return flow.block(fn)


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
    return await start(checkpoint_path=checkpoint_path, resource_poll_interval=poll_interval_s)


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
        fields.setdefault("attributes", {})["asyncflow.workflow_id"] = workflow_id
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
