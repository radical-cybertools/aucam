"""The public API must not change by accident (see tests/api_snapshot.py)."""

from __future__ import annotations

import json

from tests.api_snapshot import SNAPSHOT, differences, snapshot


def test_public_api_matches_the_snapshot() -> None:
    expected = json.loads(SNAPSHOT.read_text())
    diff = differences(expected, json.loads(json.dumps(snapshot())))
    assert not diff, (
        "The public API changed:\n  "
        + "\n  ".join(diff)
        + "\n\nIf this is intended, run `python -m tests.api_snapshot --update` and say "
        "in the commit message what changed for users. REMOVED / CHANGED entries "
        "break callers."
    )


def test_snapshot_reports_removed_and_changed_names() -> None:
    old = {"a": {"params": [1]}, "b": {}}
    new = {"a": {"params": [2]}, "c": {}}
    assert differences(old, new) == [
        "CHANGED  a.params: [1] -> [2]",
        "REMOVED  b",
        "ADDED    c",
    ]


def test_appended_fields_are_compatible_reordered_fields_are_not() -> None:
    old = {"C": {"field_order": ["a", "b"]}}
    assert differences(old, {"C": {"field_order": ["a", "b", "c"]}}) == [
        "ADDED    C.field_order: appended ['c'] (compatible)"
    ]
    assert differences(old, {"C": {"field_order": ["a", "c", "b"]}}) == [
        "CHANGED  C.field_order: ['a', 'b'] -> ['a', 'c', 'b']"
    ]
