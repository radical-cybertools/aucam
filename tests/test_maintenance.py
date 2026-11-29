"""Small maintainability fixes: keyword detection (M10), AsyncFlow adapter (M2)."""

from __future__ import annotations

import pytest

from src.aucam import _asyncflow
from src.aucam.campaign import _wants_context, _wants_flow, _wants_reporter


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
    assert _wants_reporter(fn) is _wants_flow(fn) is _wants_context(fn) is expected


def test_star_parameters_do_not_count() -> None:
    assert not _wants_reporter(_star) and not _wants_context(_star)


def test_uninspectable_callables_do_not_raise() -> None:
    for fn in (print, len, object()):
        _wants_reporter(fn), _wants_flow(fn), _wants_context(fn)  # no exception


class _Engine:
    def __init__(self) -> None:
        self.events: list = []

    def _emit(self, event_type, **fields) -> None:
        self.events.append((event_type, fields))


def test_adapter_degrades_without_asyncflow_internals() -> None:
    bare = object()
    assert _asyncflow.telemetry(bare) is None
    assert _asyncflow.event_log(None) == [] and _asyncflow.event_log(bare) == []
    assert _asyncflow.jsonl_location(None) == (None, None)
    _asyncflow.emit(bare, "TaskStarted", task_id="x")  # no _emit: nothing, no error


def test_adapter_emits_through_the_engine() -> None:
    eng = _Engine()
    _asyncflow.emit(eng, "TaskStarted", task_id="x")
    assert eng.events == [("TaskStarted", {"task_id": "x"})]
