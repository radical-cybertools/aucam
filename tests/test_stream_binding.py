"""The edge that closes E6's loop: Model B's stream, bound where `preorg_score` can see it.

**What this is a regression against.** Job `24974004` (2026-12-04) ran the real campaign for
twenty minutes and aborted:

    CampaignAborted: 3 consecutive failed runs (max_failed_cycles=3); first failing task
    l0_s7_preorg_score (preorg_score): StreamUnavailable: no stream bound for model
    'pocket_preorg'

`bind_stream` had no caller outside IMPRESS's own module and tests, and
`RomeSurrogateStream` was constructed only in ROME's tests. Both halves existed, both were
tested, and nothing a campaign ran connected them -- the shape `assign_scaffolds` had before
asteer item 143. ROME's own log says `started inference stream 'pocket_preorg'` at the moment
the client refused, so this was a MISSING BINDING and not a sick stream (asteer item 149;
item 148 is the stream task dying, which is separate and still open).

These tests deliberately do **not** build a `rome.Manager`: that needs Dragon. They test the
seam -- who binds, who waits, and what happens when nobody did -- which is where the defect
was.
"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
if str(ASD) not in sys.path:
    sys.path.insert(0, str(ASD))

import workflows  # noqa: E402

design_client = pytest.importorskip(
    "impress_a.tools.asteer_design_agents",
    reason="the IMPRESS checkout is not importable",
)
SOURCE = (ASD / "workflows.py").read_text()


def _code() -> str:
    """The shipped module with comments stripped.

    Comments are stripped for the reason joint 0 had to be rewritten in asteer item 144: a
    check for a thing must not be satisfied by prose ABOUT the thing, and this file now
    carries several comments naming `bind_stream`.
    """
    return "\n".join(line.split("#", 1)[0] for line in SOURCE.splitlines())


class _Spec:
    """Only what `_await_stream` reads. The real `CampaignSpec` needs a loaded YAML."""

    def __init__(self, stages):
        self.stages = list(stages)


class _Fake:
    """A stream in the shape the client validates: same model, a version, one value."""

    def __init__(self):
        self.asked = 0

    def score(self, request):
        from asteer.contracts.surrogate import SurrogateResponse

        self.asked += 1
        return SurrogateResponse(request_id=request.request_id, model_id=request.model_id,
                                 version=3, values={"preorg_score": 0.25})


# ---------------------------------------------------------------------------
# the binding itself
# ---------------------------------------------------------------------------


def test_the_campaign_binds_a_stream_at_all():
    """The whole of item 149, as one assertion that costs no allocation."""
    assert "bind_stream(" in _code(), (
        "nothing in the campaign binds Model B's stream, so preorg_score raises "
        "StreamUnavailable however healthy the stream is"
    )


def test_the_binding_is_released_when_the_surrogate_stops():
    """A binding outliving its stream turns a refusal into a timeout, which is worse."""
    assert "unbind_stream(" in _code()


def test_the_client_timeout_outlasts_the_task_it_runs_inside():
    """`preorg_score` declares walltime_s: 120; RomeSurrogateStream defaults to 30.

    A client that gives up before its own task is allowed to finish turns a slow stream into
    a failed design, and three of those into an aborted workflow.
    """
    match = re.search(r"stream_timeout_s: float = ([0-9.]+)", SOURCE)
    assert match, "the surrogate block does not state the design client's timeout"
    assert 30.0 < float(match.group(1)) <= 120.0


def test_a_bound_stream_is_consulted_and_an_unbound_one_refuses_by_name():
    """Both directions, because only the pair rules out a stub that always answers."""
    fake = _Fake()
    features = {"pocket_geometry": [0.0] * 9}

    # **`_ask` is a coroutine since IMPRESS `95dcb8f`** (Q2, the async surrogate client), and
    # this test called it synchronously -- so it asserted on a coroutine object and had been
    # failing against that checkout rather than against anything here. Found 2026-12-15 while
    # reading S1b's floor; it is cross-repo drift, not S1b's, and the fix is to await it.
    with design_client.bound_stream(design_client.MODEL_B, fake):
        answer = asyncio.run(
            design_client._ask(design_client.MODEL_B, features, None, None))
    assert answer.version == 3 and fake.asked == 1

    with pytest.raises(design_client.StreamUnavailable):
        asyncio.run(design_client._ask(design_client.MODEL_B, features, None, None))


# ---------------------------------------------------------------------------
# the wait, which is what turns a race into a refusal
# ---------------------------------------------------------------------------


def test_an_arm_that_never_asks_model_b_does_not_wait():
    """The control arm declares no preorg_score stage; a mock chain has no ROME at all.

    If this ever hangs, every CPU smoke run hangs with it -- which is item 144's lesson
    (nobody may be made to pay for a stage they do not run) one layer out.
    """
    asyncio.run(workflows._await_stream(_Spec(["rfd3_anchored_design", "packmin"]), 30.0))


def test_an_arm_that_asks_model_b_proceeds_once_the_stream_is_bound():
    """**Every SERVED id, because that is what `preorg_score` asks for** (S1b).

    This bound `MODEL_B`, the trained id, and nothing binds under it since R2b -- which is
    the defect job `25392451` spent an hour on, with 29 design launches refusing after 120 s
    while both per-property streams ran and heartbeated.
    """
    from contextlib import ExitStack

    from asteer.promotion import promotable_ids

    with ExitStack() as stack:
        for model_id in promotable_ids(design_client.MODEL_B):
            stack.enter_context(design_client.bound_stream(model_id, _Fake()))
        asyncio.run(workflows._await_stream(_Spec([workflows.PREORG_STAGE]), 5.0))


def test_binding_only_the_trained_id_is_not_enough():
    """The exact state the leg was in: a binding under an id nothing asks for."""
    from asteer.promotion import promotable_ids

    for model_id in promotable_ids(design_client.MODEL_B):
        design_client.unbind_stream(model_id)
    with design_client.bound_stream(design_client.MODEL_B, _Fake()):
        with pytest.raises(RuntimeError) as exc:
            asyncio.run(workflows._await_stream(_Spec([workflows.PREORG_STAGE]), 0.0))
    assert "pocket_preorg.preorg_rmsd" in str(exc.value)


def test_an_unbound_stream_refuses_by_name_rather_than_aborting_three_cycles():
    """The message must name the model and the stage, not the consumer that noticed.

    `CampaignAborted ... first failing task l0_s7_preorg_score` is what job 24974004 said,
    and it points at the client rather than the missing binding.
    """
    design_client.unbind_stream(design_client.MODEL_B)
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(workflows._await_stream(_Spec([workflows.PREORG_STAGE]), 0.0))

    message = str(exc.value)
    assert design_client.MODEL_B in message
    assert workflows.PREORG_STAGE in message
    assert "surrogate workflow" in message


def test_the_design_block_actually_calls_the_wait():
    """A helper nothing calls is the defect this episode is about, one level down."""
    assert "_await_stream(" in _code().split("def make_design_block(", 1)[1]


# ---------------------------------------------------------------------------
# item 148: the next run has to be able to say what the stream did
# ---------------------------------------------------------------------------


def test_the_surrogate_reports_what_the_stream_says_about_itself():
    """In job 24974004 ROME printed two lines in twenty minutes and nothing when it died.

    This does not fix item 148 -- the cause is still unknown -- it makes the next run
    evidence. `status` is the field that would have named the failure.
    """
    code = _code()
    assert 'report()' in code and '"streams"' in code
    assert '"status"' in code or "health.get(\"status\")" in code
