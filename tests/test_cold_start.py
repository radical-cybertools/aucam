"""A design launch that ABORTED still reports the designs it built (asteer item 155).

**What this is a regression against.** Job `24997729` (2026-12-05) ran E6 for 38 minutes on an
A100 node and produced zero labels. Every design round ends in `preorg_score`; it refused --
correctly -- against an empty registry; three refusals aborted the launch at
`max_failed_cycles=3`; and an aborted launch wrote no labels, because the scaffold pass,
`select_designs` and the closing report all sat AFTER the `await` that re-raised. No labels, no
training round, no promotion, no published version, back to the refusal. The four aborted
launches cost 0.2622 + 0.2667 + 0.2222 + 0.2289 = 0.9800 GPU-h and the campaign's entire
`spent_gpu_h` was 0.9801: every GPU-hour went into launches that wrote nothing.

**The designs were there the whole time.** `_settle` absorbs each reaped round's lineages into
the tree before `max_failed_cycles` raises, and four layers below this one already accept a
failed launch's designs -- IMPRESS keeps a lineage whose stage never ran rankable-and-flagged
rather than FAILED (backlog 108), `feasible` tests only objectives that declare a bound and
`induced_fit_risk` declares none, a missing metric neither dominates nor is dominated, and
`controller.on_complete` reads `final_metrics["designs"]` with no return-code gate.

These tests drive the real `design` body with stubs for everything it calls out to, because the
defect was in its CONTROL FLOW and a source-level assertion would pass on prose about it.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
if str(ASD) not in sys.path:
    sys.path.insert(0, str(ASD))

import workflows  # noqa: E402


class Aborted(RuntimeError):
    """Stands in for `impress_a.runtime.executor.CampaignAborted`, which is a RuntimeError.

    Spelled locally so these tests do not need the IMPRESS checkout importable. The base
    class is the part under test: `design` catches `Exception`, and a `BaseException`
    subclass would not be covered -- nor should it be, which is `test_a_cancelled_launch`.
    """


class _Spec:
    campaign_id = "design"
    root = ""
    stages = ["rfd3_anchored_design", "preorg_score"]
    objectives: list = []


class _Sink:
    def __init__(self):
        self.reports: list[Any] = []
        self.fail = False

    async def report(self, digest):
        if self.fail:
            raise OSError("the sink is gone")
        self.reports.append(digest)


class _Digest:
    def __init__(self, status):
        self.status = status


class _Observe:
    def digest(self, status):
        return _Digest(status)


class _Mgr:
    def __init__(self):
        self.executor = type("E", (), {"cpu_share": None, "tree": object()})()

    def observe(self):
        return _Observe()


class _Imp:
    """Only what `design` calls. `run_with_sink` is the seam under test."""

    def __init__(self, raises: BaseException | None = None):
        self.raises = raises
        self.sink = _Sink()

    def load_spec(self, _path):
        return _Spec()

    def narrow_budget(self, _spec, _limit):
        return []

    def fit_resources(self, _spec, _res):
        return None

    def build_roles(self, *_a, **_k):
        return {}

    def registry_cls(self):
        return type("R", (), {"load": lambda self: {}})()

    def manager_cls(self, *_a, **_k):
        return _Mgr()

    def sink_cls(self, *_a, **_k):
        return self.sink

    async def run_with_sink(self, _mgr, _sink, **_k):
        if self.raises is not None:
            raise self.raises
        return type("Res", (), {"stop_reason": "done"})()


DESIGNS = [{"design_dir": "/runs/d1", "node_id": "n1"},
           {"design_dir": "/runs/d2", "node_id": "n2"}]


@pytest.fixture
def harness(monkeypatch, tmp_path):
    """`design` with everything it calls out to stubbed, returning (run, imp, state)."""
    state: dict[str, Any] = {"selected": DESIGNS, "select_raises": None, "sink": None}

    async def _no_wait(*_a, **_k):
        return None

    def _select(_tree, _objs, *, top_k):
        if state["select_raises"] is not None:
            raise state["select_raises"]
        return list(state["selected"])[:top_k]

    monkeypatch.setattr(workflows, "_await_stream", _no_wait)
    monkeypatch.setattr(workflows, "select_designs", _select)
    def _sink(_cls, _reporter, extra):
        # `extra` is the dict `design` fills in and the report carries as `final_metrics`.
        # Captured here because asserting on it is the whole point: `designs` is what
        # `controller.on_complete` fans out into label launches.
        state["extra"] = extra
        return state["sink"]

    monkeypatch.setattr(workflows, "_tagged_sink", _sink)
    # `assign_scaffolds` is imported function-locally from IMPRESS; the checkout need not be
    # importable for this seam, and its failure is already handled by the inner `except`.
    monkeypatch.setitem(sys.modules, "impress_a.core.scaffolds",
                        type(sys)("impress_a.core.scaffolds"))
    sys.modules["impress_a.core.scaffolds"].assign_scaffolds = lambda _tree: type(
        "P", (), {"rule": "r", "nodes": 2, "sequenced": 2, "groups": 1,
                  "usable_groups": 1, "reassigned": 0, "unreadable": {}})()

    def run(raises=None, **kw):
        imp = _Imp(raises)
        state["sink"] = imp.sink
        monkeypatch.setattr(workflows, "_impress", lambda: imp)
        block = workflows.make_design_block(
            "spec.yaml", str(tmp_path), top_k=4, **kw)
        return block, imp, state

    return run


def test_an_aborted_launch_reports_the_designs_it_built(harness):
    """THE REGRESSION. The launch still fails, and the controller still gets its designs."""
    block, imp, state = harness(raises=Aborted("3 consecutive failed runs"))
    captured: dict = {}

    async def go():
        await block(reporter=captured, context={"tag": "collect"})

    with pytest.raises(Aborted):
        asyncio.run(go())

    # The report that carries `final_metrics` was emitted, and it names the abort.
    assert imp.sink.reports, "an aborted launch emitted no final report"
    assert imp.sink.reports[-1].status == "aborted"

    # AND IT CARRIES THE DESIGNS. This is the assertion job 24997729 would have failed:
    # `controller.on_complete` reads exactly this key, with no return-code gate, so a
    # non-empty list here is a label launch and an empty one is the deadlock.
    extra = state["extra"]
    assert extra["designs"] == DESIGNS
    assert "Aborted" in extra["run_error"], extra["run_error"]


def test_the_abort_still_propagates(harness):
    """`rc=1` is the truth about a launch that failed three rounds; it must not be swallowed."""
    block, _imp, _state = harness(raises=Aborted("boom"))
    with pytest.raises(Aborted, match="boom"):
        asyncio.run(block(reporter={}, context={}))


def test_a_selection_that_fails_during_an_abort_does_not_mask_the_cause(harness):
    """The original exception is what propagates -- item 148 cost three allocations to this."""
    block, _imp, state = harness(raises=Aborted("the real cause"))
    state["select_raises"] = ValueError("selection blew up")
    with pytest.raises(Aborted, match="the real cause"):
        asyncio.run(block(reporter={}, context={}))


def test_a_report_that_fails_during_an_abort_does_not_mask_the_cause(harness):
    """Same rule one layer out: the sink dying must not rename the failure."""
    block, imp, _state = harness(raises=Aborted("the real cause"))
    imp.sink.fail = True
    with pytest.raises(Aborted, match="the real cause"):
        asyncio.run(block(reporter={}, context={}))


def test_a_cancelled_launch_does_not_try_to_report(harness):
    """`Exception`, not `BaseException`.

    A cancelled launch cannot report, and awaiting one inside `CancelledError` turns a clean
    cancel into a traceback. This is why the handler is not `except BaseException`.
    """
    block, imp, _state = harness(raises=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(block(reporter={}, context={}))
    assert not imp.sink.reports, "a cancelled launch tried to report"


def test_the_success_path_still_reports_stopped(harness):
    """The path that already worked is unchanged, including the digest's status."""
    block, imp, _state = harness()
    asyncio.run(block(reporter={}, context={}))
    assert [r.status for r in imp.sink.reports] == ["stopped"]
