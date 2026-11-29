"""The parts of AsyncFlow that AuCaM uses without a public API, in one place (M2).

radical.asyncflow exposes no public accessors for its telemetry object, the
in-memory event log, where the JSONL file goes, or for emitting an event, so
AuCaM reads private attributes.  Keeping every such use here means an
AsyncFlow release that renames one breaks this module only, and each
accessor degrades to "no telemetry" instead of raising.  Checked against
radical.asyncflow 0.7.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)
_warned: set[str] = set()


def _missing(what: str) -> None:
    if what not in _warned:
        _warned.add(what)
        logger.debug("[ASYNCFLOW] %s not available in this radical.asyncflow", what)


def telemetry(flow: Any) -> Any:
    """The engine's telemetry object, or None (telemetry off, or no such attribute)."""
    return getattr(flow, "_telemetry", None)


def event_log(tel: Any) -> list:
    """The telemetry's in-memory event list (newest last); empty if unavailable."""
    log = getattr(tel, "_event_log", None) if tel is not None else None
    if log is None:
        if tel is not None:
            _missing("telemetry._event_log")
        return []
    return log


def jsonl_location(tel: Any) -> tuple[str | None, str | None]:
    """(directory, session id) of the telemetry JSONL files; (None, None) if unknown."""
    if tel is None:
        return None, None
    return getattr(tel, "_checkpoint_path", None), getattr(tel, "_session_id", None)


def emit(flow: Any, event_type: str, **fields: Any) -> None:
    """Emit a telemetry event through the engine; nothing if it cannot."""
    fn = getattr(flow, "_emit", None)
    if fn is None:
        _missing("WorkflowEngine._emit")
        return
    fn(event_type, **fields)
