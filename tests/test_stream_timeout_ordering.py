"""The two stream timeouts, and the order between them that makes either one work.

[183](asteer `plans/BACKLOG.md`), job `25166319`, 2026-12-10 -- the first stack captured in four
jobs that ended in a dead window. Three threads were blocked inside one stream dictionary at the
same moment, in three DIFFERENT operations: a scan, a write and a point get. So no call pattern
was pathological -- the dictionary had stopped serving, and Dragon's own timeout default is
`None`.

**There are two numbers and they are not interchangeable.**

* `SurrogateService.stream_timeout_s` (**110 s**, here) is what a DESIGN waits for one SCORE: a
  whole round trip, including the model computing. Item 149 sized it so a client cannot give up
  before the task it runs inside is allowed to finish.
* `rome.stream.DEFAULT_STREAM_DDICT_TIMEOUT_S` is what ONE dictionary operation may take -- a put
  or a get on a store holding only requests in flight.

**The order is the invariant, and it is what was broken.** `SurrogateStreamClient.score` checks
its deadline BETWEEN polls while the poll itself was unbounded, so a blocked operation meant the
110 s was never reached: the client sat **743 s**. A per-operation bound at or above the client's
wait would leave that deadline just as unreachable. So the dictionary bound must be STRICTLY
BELOW the client's wait, and that is the whole content of this file.

**It pins configuration, not behaviour.** `rome._substrate.allocate_store` ignores allocation
kwargs off a Dragon runtime, so there is no bounded dictionary to observe here. The behaviour's
confirmation is the next 183 recurrence, which should end in a `StreamUnavailable` naming a
timeout rather than in a silent dead window.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
sys.path.insert(0, str(ASD))

workflows = pytest.importorskip("workflows", reason="the asd_campaign package is not importable")
rome_stream = pytest.importorskip("rome.stream", reason="the ROME checkout is not installed")


def _client_wait_s() -> float:
    """The shipped default of what a design waits for one score."""
    sig = inspect.signature(workflows.SurrogateService.__init__)
    param = sig.parameters.get("stream_timeout_s")
    assert param is not None, (
        "SurrogateService no longer takes `stream_timeout_s`; this file compares it against "
        "ROME's per-operation bound and cannot do so without it")
    return float(param.default)


def test_the_per_operation_bound_is_strictly_below_what_a_design_waits():
    """THE INVARIANT. Invert it and the client's deadline is unreachable again."""
    op = float(rome_stream.DEFAULT_STREAM_DDICT_TIMEOUT_S)
    wait = _client_wait_s()
    assert op < wait, (
        f"a stream dictionary operation may take {op}s while a design waits only {wait}s for "
        f"the whole score. At or above the client's wait, a blocked operation still runs past "
        f"it and `score` never reaches its own deadline -- which is exactly what item 183's "
        f"stack showed, 743 s against a 110 s wait")


def test_the_bound_leaves_room_for_the_round_trip_it_sits_inside():
    """Not merely below: far enough below that a bounded operation still leaves the client
    time to report, rather than both expiring together and the cause being ambiguous.
    """
    op = float(rome_stream.DEFAULT_STREAM_DDICT_TIMEOUT_S)
    wait = _client_wait_s()
    assert op <= wait / 2, (
        f"{op}s is more than half the client's {wait}s wait. A dictionary operation is a put "
        f"or a get; the client's wait covers the model computing as well, so these should not "
        f"be the same order of magnitude")


def test_the_dictionary_bound_exists_at_all():
    """Guards the import this file rests on: a rename upstream must fail here, not silently
    stop comparing anything."""
    assert rome_stream.DEFAULT_STREAM_DDICT_KWARGS.get("timeout") is not None, (
        "ROME ships an unbounded stream dictionary again -- item 183")
    assert (rome_stream.DEFAULT_STREAM_DDICT_KWARGS["timeout"]
            == rome_stream.DEFAULT_STREAM_DDICT_TIMEOUT_S), (
        "the kwarg and the named constant have drifted apart; the constant is what this file "
        "and ROME's own tests compare against, so the kwarg is what would silently stop "
        "matching the thing everyone reads")


def test_the_health_probe_bound_is_not_confused_with_either():
    """A third number exists and is none of their business (item 166).

    `stream_probe_timeout_s` bounds the health POLL, whose answer nothing waits on -- it is one
    log line. Asserted here because it is the number a later reader is most likely to reach for
    by mistake when sizing the other two.
    """
    sig = inspect.signature(workflows.SurrogateService.__init__)
    probe = float(sig.parameters["stream_probe_timeout_s"].default)
    assert probe < _client_wait_s(), "the health poll outlives what a design waits for a score"
    assert probe != float(rome_stream.DEFAULT_STREAM_DDICT_TIMEOUT_S), (
        "the health-poll bound and the per-operation dictionary bound are the same number; "
        "they answer different questions and a coincidence here reads as a relationship")
