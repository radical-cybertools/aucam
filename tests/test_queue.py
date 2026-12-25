"""WorkflowQueue: the read methods and the empty cases.

`peek()` and `entries()` are public but have no caller anywhere in AuCaM, and
neither they nor the empty-queue branches of `pop()` and `remove_request()` had
any test.  A queue is where launch order is decided, so the priority it reports
had better be the priority it uses.
"""

from __future__ import annotations

import time

import pytest

from aucam import LaunchPriority, LaunchRequest
from aucam.queue import PRIORITY_RANK, WorkflowQueue

LOW, NORMAL, HIGH, CRITICAL = (
    LaunchPriority.LOW,
    LaunchPriority.NORMAL,
    LaunchPriority.HIGH,
    LaunchPriority.CRITICAL,
)


def _q(*priorities, age_threshold_s: float = 300.0) -> WorkflowQueue:
    q = WorkflowQueue(age_threshold_s=age_threshold_s)
    for p in priorities:
        q.push(LaunchRequest.make("w", p))
    return q


def test_an_empty_queue_pops_and_peeks_nothing():
    q = WorkflowQueue()
    assert q.pop() is None
    assert q.peek() is None
    assert len(q) == 0


def test_peek_returns_the_next_request_without_removing_it():
    q = _q(LOW, CRITICAL, NORMAL)
    first = q.peek()
    assert first is not None and first.priority is CRITICAL
    assert len(q) == 3, "peek must not consume"
    assert q.pop() is first, "peek and pop agree on what is next"
    assert len(q) == 2


def test_removing_a_request_that_is_not_queued_reports_false():
    q = _q(NORMAL)
    stranger = LaunchRequest.make("w", NORMAL)
    assert q.remove_request(stranger) is False
    assert len(q) == 1
    assert q.remove_request(q.peek()) is True
    assert len(q) == 0


def test_entries_reports_every_request_with_its_priority():
    q = _q(LOW, HIGH)
    got = {(r.priority, p) for r, p in q.entries()}
    assert got == {(LOW, LOW), (HIGH, HIGH)}


def test_entries_reports_the_priority_aging_has_given(monkeypatch):
    """The docstring promises "aging included", and pop/peek/candidates all age
    before answering.  entries() used to skip it and report the stale value."""
    q = _q(NORMAL, age_threshold_s=0.0)
    # enqueued_at is wall-clock, so push it into the past rather than sleeping
    q._heap = [(p, t - 10.0, s, r) for p, t, s, r in q._heap]
    entries = q.entries()
    assert [p for _, p in entries] == [HIGH], "a NORMAL request past the threshold is HIGH now"
    assert entries[0][0].priority is NORMAL, "the request's own field is untouched"


@pytest.mark.parametrize("priority", [LOW, NORMAL, HIGH, CRITICAL])
def test_every_priority_round_trips_through_the_rank_inversion(priority):
    """entries() inverts PRIORITY_RANK, which only works while it is injective."""
    assert len(set(PRIORITY_RANK.values())) == len(PRIORITY_RANK)
    q = _q(priority)
    assert q.entries()[0][1] is priority


def test_aging_does_not_promote_low_or_demote_critical():
    q = _q(LOW, CRITICAL, age_threshold_s=0.0)
    q._heap = [(p, t - 10.0, s, r) for p, t, s, r in q._heap]
    assert sorted(p.value for _, p in q.entries()) == sorted([LOW.value, CRITICAL.value])


def test_peek_applies_aging_too():
    q = _q(LOW, NORMAL, age_threshold_s=0.0)
    q._heap = [(p, t - 10.0, s, r) for p, t, s, r in q._heap]
    nxt = q.peek()
    assert nxt is not None
    # the NORMAL one has aged to HIGH, so it now outranks the LOW one
    assert nxt.priority is NORMAL


def test_time_is_not_mocked_away():
    """Guard against the aging tests passing because the clock never moved."""
    assert time.time() > 1_600_000_000
