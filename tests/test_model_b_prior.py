"""The production caller that gives Model B something to serve before it has data.

**The deadlock this is here to break**, measured over five jobs (asteer items 155, 160, 163):
`preorg_score` is the design chain's last stage, it asks Model B for a score, a cold registry
has nothing promoted, so the agent raises; `ExecutionResults.qc_for` stamps a lineage whose
task raised `FAIL` with **no failed gate**; `tree.live()` keeps only `eligible_for_front`
nodes; the selection returns nothing; no label is written; Model B is never trained; it is
still unpromoted on the next cycle.

**And the known failure shape is the reason this file exists at all.** Item 149 cost three
allocations because `bind_stream` had a caller in no production path -- both halves existed and
nothing connected them. A prior that `asteer` can admit and `ROME` can write, with nothing in a
campaign seeding it, is that defect again. So what is asserted here is the **edge**: that the
block seeds, that it seeds *before* `manager.start()`, that it does not re-seed, and that what
comes out the far end of registry -> gate -> pointer -> `load_promoted` -> `respond` is a real
`SurrogateResponse` carrying CON-5's `(model_id, version)`.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.test_surrogate_workflows import (  # noqa: F401 -- the stubs are the harness
    ASD,
    EXAMPLE,
    ROME,
    _FakeManager,
    _FakeReporter,
    _polled,
    _service,
    _stub_rome,
    asd_workflows,
    needs_rome,
)

MODEL_B = "pocket_preorg"


def _registry(tmp_path: Path):
    reg = pytest.importorskip("asteer.registry")
    return reg.ModelRegistry(str(tmp_path / "registry"))


# ---------------------------------------------------------------------------
# seeding itself
# ---------------------------------------------------------------------------


@needs_rome
def test_a_cold_registry_gets_a_prior_and_the_gate_is_what_admits_it(tmp_path):
    """The decision carries an id and the pointer names one concrete version, so CON-6 is used
    rather than routed around. Read back off the registry, not off the return value."""
    asd_workflows.rome_example_dir(str(ROME))
    root = str(tmp_path / "registry")
    version = asd_workflows.seed_prior_version(MODEL_B, root)

    registry = _registry(tmp_path)
    promoted = registry.promoted(MODEL_B)
    assert version == 0 and promoted is not None and promoted.version == 0

    manifest = registry.read_manifest(MODEL_B, 0)
    assert manifest.promoted and manifest.promoting_decision_id.startswith("prior-")
    assert manifest.corpus_size == 0
    assert manifest.featuriser is None, "a prior reads no features and must not claim one"
    assert manifest.trained_on is None, "a prior fitted nothing and must not claim a corpus"


@needs_rome
def test_seeding_twice_promotes_once_because_a_restart_must_not_re_seed(tmp_path):
    """The no-op is what makes this safe to leave in a config for ever: once a fitted version
    is promoted, the prior is retired by nobody editing anything."""
    asd_workflows.rome_example_dir(str(ROME))
    root = str(tmp_path / "registry")
    assert asd_workflows.seed_prior_version(MODEL_B, root) == 0
    assert asd_workflows.seed_prior_version(MODEL_B, root) is None
    assert _registry(tmp_path).promoted(MODEL_B).version == 0
    assert len(_registry(tmp_path).versions(MODEL_B)) == 1, "a second prior was published"


@needs_rome
def test_a_promoted_fitted_version_is_not_displaced_by_a_prior(tmp_path):
    """The retirement case, with a real promoted version standing in the prior's place. This is
    the one that must hold on every restart after Model B has been trained."""
    pytest.importorskip("asteer.registry")
    asd_workflows.rome_example_dir(str(ROME))
    from asteer.contracts import ModelManifest, PromotionDecision, PromotionOutcome

    root = str(tmp_path / "registry")
    registry = _registry(tmp_path)
    registry.publish(ModelManifest(
        model_id=MODEL_B, version=0, trained_at="2026-12-06T00:00:00+00:00",
        corpus_size=40, git_sha="deadbee", featuriser="pocket-geom-1",
        trained_on="corpus-1"))
    registry.promote(PromotionDecision(
        decision_id="real-1", model_id=MODEL_B, to_version=0,
        outcome=PromotionOutcome.PROMOTE, decided_at="2026-12-06T00:00:01+00:00",
        rationale="a fitted version"))

    assert asd_workflows.seed_prior_version(MODEL_B, root) is None
    assert registry.promoted(MODEL_B).version == 0
    assert registry.read_manifest(MODEL_B, 0).promoting_decision_id == "real-1"
    assert registry.read_manifest(MODEL_B, 0).corpus_size == 40, "a prior overwrote it"


def test_a_prior_is_refused_by_name_for_a_model_that_blocks_nothing(tmp_path):
    """Only Model B is the design chain's last stage. A campaign asking for a prior on A or C
    is a config error, and a silent no-op there would read as a prior that exists."""
    with pytest.raises(ValueError, match="only 'pocket_preorg'"):
        asd_workflows.seed_prior_version("aff_delta", str(tmp_path / "registry"))


# ---------------------------------------------------------------------------
# the edge -- the SERVICE, which is the part item 149 says must be asserted
# ---------------------------------------------------------------------------
#
# ~~the block~~: the seeding moved with the stream when the inference service left the
# campaign (asteer item 175), and it had to -- a prior exists so that the FIRST design round
# has something to score against, and the service is now what is up before that round starts.
# Everything asserted below is unchanged in substance, which is the claim worth checking: the
# ordering, the opt-in and the far end of the chain are properties of seeding and not of where
# it ran.


def test_the_service_seeds_only_when_the_campaign_asked(tmp_path, monkeypatch):
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(asd_workflows, "seed_prior_version",
                        lambda m, r: seen.append((m, r)))
    _stub_rome(monkeypatch, _FakeManager())
    asyncio.run(_polled(_service(tmp_path), times=1))
    assert seen == [], "a service nobody opted in for seeded a prior"


def test_the_service_seeds_before_the_stream_starts(tmp_path, monkeypatch):
    """**Ordering is the assertion, not the call.** The stream task resolves the promoted
    pointer when it loads (`streams.load_promoted`), so a version promoted after
    `manager.start()` is one the running stream holds `Unavailable` against until something
    triggers a reload -- which on a cold registry is the first publication, which needs a label,
    which needs the score the stream is not serving. Seeding late reinstates the deadlock it
    was written to break.
    """
    manager = _FakeManager()
    order: list[str] = []
    monkeypatch.setattr(asd_workflows, "seed_prior_version",
                        lambda m, r: order.append("seed"))
    _stub_rome(monkeypatch, manager)

    real_start = manager.start

    async def start():
        order.append("start")
        await real_start()

    manager.start = start
    asyncio.run(_polled(_service(tmp_path, seed_prior={"pocket_preorg": True}), times=1))
    assert order[:2] == ["seed", "start"]


def test_the_config_opts_model_b_in_and_says_why(tmp_path):
    """The opt-in lives in a reviewed file. Both shipped configs, because the shakedown is the
    rehearsal and a rehearsal that skips the cold start rehearses nothing."""
    yaml = pytest.importorskip("yaml")
    configs = ASD / "campaign_configs"
    for name in ("campaign.yaml", "campaign_shakedown.yaml"):
        text = (configs / name).read_text()
        cfg = yaml.safe_load(text)
        assert cfg["surrogates"]["seed_prior"] == {MODEL_B: True}, name
        assert "min_holdout_n" in text, f"{name} does not say what retires the prior"


# ---------------------------------------------------------------------------
# the seam, end to end
# ---------------------------------------------------------------------------


@needs_rome
def test_a_seeded_prior_is_served_as_a_real_response_through_the_whole_seam(tmp_path):
    """registry -> gate -> pointer -> `load_promoted` -> `respond`, with no step stubbed.

    This is the check item 149's shape demands: every one of those halves was tested on its own
    before this episode, and the one that was never run end to end is the one that failed on a
    node. `features` is deliberately a payload no featuriser would accept -- a prior reads
    nothing, and a prior that raised on an unembeddable request would be a featuriser in
    disguise.
    """
    asd_workflows.rome_example_dir(str(ROME))
    import streams
    from asteer.contracts import SurrogateRequest
    from preorg_train_wrapper import PRIOR_VALUES, preorg_predictor

    root = str(tmp_path / "registry")
    asd_workflows.seed_prior_version(MODEL_B, root)

    served = streams.load_promoted(root, None, model_id=MODEL_B, registry_root=root,
                                   build=preorg_predictor)
    assert isinstance(served, streams.ServedModel), getattr(served, "reason", served)

    response = served.respond(SurrogateRequest(
        request_id="r-1", model_id=MODEL_B, features={"nothing": "a prior reads no features"},
        node_id="n000001"))
    assert (response.model_id, response.version) == (MODEL_B, 0), "CON-5"
    assert response.values == pytest.approx(PRIOR_VALUES)
    assert response.sigmas == {}, "an uncalibrated B reports no sigma (preorg_score's spec)"


@needs_rome
def test_an_unseeded_registry_still_refuses_so_the_prior_is_what_changed(tmp_path):
    """The control for the test above. Without seeding the same call reads `Unavailable` with
    CON-6's reason -- so what that test measures is the prior, not a loader that would have
    served something anyway."""
    asd_workflows.rome_example_dir(str(ROME))
    import streams
    from preorg_train_wrapper import preorg_predictor

    root = str(tmp_path / "registry")
    served = streams.load_promoted(root, None, model_id=MODEL_B, registry_root=root,
                                   build=preorg_predictor)
    assert isinstance(served, streams.Unavailable)
    assert "no promoted version" in served.reason
