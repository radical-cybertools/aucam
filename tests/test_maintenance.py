"""Small maintainability fixes: keyword detection (M10), AsyncFlow adapter (M2)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from aucam import _asyncflow
from aucam.campaign import _wants_context, _wants_reporter
from aucam.spec import accepts_keyword


def _pos_only(reporter, flow, context, /): ...
def _keywords(reporter, flow, context): ...
def _kw_only(*, reporter, flow, context): ...
def _star(*reporter, **context): ...
def _none(x): ...


@pytest.mark.parametrize(
    ("fn", "expected"),
    [(_pos_only, False), (_keywords, True), (_kw_only, True), (_none, False)],
)
def test_keyword_detection_is_the_same_for_all_three(fn, expected) -> None:
    assert _wants_reporter(fn) is accepts_keyword(fn, "flow") is _wants_context(fn) is expected


def test_star_parameters_do_not_count() -> None:
    assert not _wants_reporter(_star) and not _wants_context(_star)


def test_uninspectable_callables_do_not_raise() -> None:
    for fn in (print, len, object()):
        _wants_reporter(fn), accepts_keyword(fn, "flow"), _wants_context(fn)  # no exception


class _Telemetry:
    """Stands in for rhapsody's TelemetryManager: a session id and emit()."""

    def __init__(self, session: str | None = "s.0001") -> None:
        self.session_id = session
        self.events: list = []

    def emit(self, event) -> None:
        self.events.append(event)


class _Flow:
    def __init__(self, backend_name: str | None = "concurrent") -> None:
        self.backend = SimpleNamespace(name=backend_name)


def test_adapter_degrades_without_asyncflow_internals() -> None:
    bare = object()
    assert _asyncflow.session_id(None) is None and _asyncflow.session_id(bare) is None
    assert _asyncflow.event_log(None) == [] and _asyncflow.event_log(bare) == []
    _asyncflow.emit(bare, None, "TaskStarted", task_id="x")  # no telemetry: nothing
    _asyncflow.emit(bare, _Telemetry(session=None), "TaskStarted", task_id="x")  # no session
    _asyncflow.emit(_Flow(), _Telemetry(), "NoSuchEvent", task_id="x")  # unknown type


def test_adapter_emits_rhapsody_events_through_the_public_api() -> None:
    tel = _Telemetry()
    _asyncflow.emit(
        _Flow(),
        tel,
        "TaskStarted",
        task_id="x",
        workflow_id="wf-1",
        attributes={"aucam.campaign": "c"},
    )
    assert len(tel.events) == 1
    event = tel.events[0]
    assert type(event).__name__ == "TaskStarted"
    assert (event.task_id, event.session_id, event.backend) == ("x", "s.0001", "concurrent")
    # rhapsody's events carry the workflow id as an attribute, not a field.
    assert event.attributes["asyncflow.workflow_id"] == "wf-1"
    assert event.attributes["aucam.campaign"] == "c"
    assert event.event_id and event.event_time and event.emit_time


def test_an_event_the_engine_cannot_name_a_backend_for_still_goes_out() -> None:
    tel = _Telemetry()
    _asyncflow.emit(object(), tel, "TaskCompleted", task_id="x", duration_seconds=1.5)
    assert tel.events and tel.events[0].backend == ""
