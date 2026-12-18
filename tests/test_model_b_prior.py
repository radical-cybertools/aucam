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

# **The SERVED id, not the trained one, and the distinction is R2b's** (S1b). Model B trains
# once under `pocket_preorg` and publishes one version per property, each with its own promoted
# pointer; the design client asks for the per-property ids and nothing asks for the trained one.
# These tests are about the seeding MECHANISM, so they exercise it where it now runs. The
# trained id keeps its v1-v5 as evidence (decision ii) and seeding it is refused by name.
MODEL_B = "pocket_preorg.ligand_rmsf"
MODEL_B_TRAINED = "pocket_preorg"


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
    with pytest.raises(ValueError, match="pocket_preorg"):
        asd_workflows.seed_prior_version("aff_delta", str(tmp_path / "registry"))


def test_a_per_property_id_nothing_declares_is_refused_too(tmp_path):
    """**The refusal was rewritten for R2b's split, not dropped** (S1-4).

    It used to read `model_id != "pocket_preorg"`, which after the split would have refused
    the very ids the campaign must now seed. Widening it to the declared expansion keeps it
    doing its job -- catching a campaign that asks for a prior nothing can provide -- and the
    new case it must catch is a per-property id `asteer.promotion` does not declare, which
    would otherwise be seeded here and refused later by the gate as `model_unknown`.
    """
    with pytest.raises(ValueError, match="pocket_preorg.ligand_rmsf"):
        asd_workflows.seed_prior_version(
            "pocket_preorg.rotamer_entropy", str(tmp_path / "registry"))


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
        # **Keyed on the TRAINED id, and unchanged by R2b** (S1b). The service reads this
        # for the served id first and then for the model that trains it, so one opt-in still
        # seeds every property. Requiring the per-property ids here would have made the split
        # a config migration for every campaign that already ships one.
        assert cfg["surrogates"]["seed_prior"] == {MODEL_B_TRAINED: True}, name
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
    # **A per-property prior serves its own property and that property's z-score**, not the
    # four-key payload the merged version served: `induced_fit_risk` is computed at the MERGE
    # since R2b commit 2, because no single version holds both properties any more.
    from asteer.risk import z_key  # noqa: PLC0415

    prop = MODEL_B.split(".", 1)[1]
    assert set(response.values) == {prop, z_key(prop)}
    assert response.values[prop] == pytest.approx(PRIOR_VALUES[prop])
    assert response.values[z_key(prop)] == 0.0, "a prior IS the corpus mean, so its z is zero"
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


# ---------------------------------------------------------------------------
# S1b: the split reaches the campaign -- [210]
# ---------------------------------------------------------------------------


def test_the_service_seeds_a_prior_for_every_id_the_design_client_will_ask_for(
        tmp_path, monkeypatch):
    """**S1-1, and it is the edge [210] was hiding in.**

    R2b made `PreorgScoreAgent` ask `pocket_preorg.<property>` per property, while the service
    looped the TRAINED id and seeded one prior under `pocket_preorg`. So every id the client
    asked for had no promoted pointer, `streams.load_promoted` refused, `preorg_score` raised,
    and the campaign re-entered the cold-start deadlock this whole file exists to break --
    with both halves correct and tested in their own repos.

    **Asserted as the two sets being EQUAL**, not as "two priors were seeded": a count would
    pass if the service seeded two ids the client never asks for. This is item 149's lesson
    written as a test rather than recalled.
    """
    from asteer.promotion import promotable_ids

    seen: list[str] = []
    monkeypatch.setattr(asd_workflows, "seed_prior_version",
                        lambda m, r: seen.append(m))
    _stub_rome(monkeypatch, _FakeManager())
    asyncio.run(_polled(_service(tmp_path, seed_prior={"pocket_preorg": True}), times=1))

    assert set(seen) == set(promotable_ids("pocket_preorg"))
    assert len(seen) == len(set(seen)), "a prior seeded twice for one id"


def test_what_the_design_client_asks_for_is_what_the_campaign_seeds(tmp_path, monkeypatch):
    """The same edge, tied to the CLIENT rather than to the contract both sides read.

    Skipped where `impress_a` is absent, because then this asserts nothing about the pairing.
    """
    design_client = pytest.importorskip("impress_a.tools.asteer_design_agents")

    asked = {f"pocket_preorg.{p}" for p in design_client.PreorgScoreAgent.PROPERTIES}
    seen: list[str] = []
    monkeypatch.setattr(asd_workflows, "seed_prior_version",
                        lambda m, r: seen.append(m))
    _stub_rome(monkeypatch, _FakeManager())
    asyncio.run(_polled(_service(tmp_path, seed_prior={"pocket_preorg": True}), times=1))
    assert set(seen) == asked


def test_model_b_is_served_under_two_ids_and_trained_as_exactly_one(tmp_path):
    """**S1-7, asserted because the whole scope correction turns on it.**

    The plan's first instruction was to put the per-property ids in `surrogates.models`. That
    list is the TRAINING unit -- `run_campaign.surrogate_models` keeps a round and a stream in
    step through it -- so doing that would have declared two rounds for Model B, each refitting
    what the other did. The config is unchanged and the expansion happens in the service.
    """
    service = _service(tmp_path)
    assert service.models == ("pocket_preorg",), "the training unit must not have grown"
    served = [sid for _, sid in service._served_ids()]
    assert served == ["pocket_preorg.preorg_rmsd", "pocket_preorg.ligand_rmsf"]
    assert "pocket_preorg" not in served, (
        "the legacy id keeps its registry (decision ii) but must not be served again"
    )


def test_an_unsplit_model_is_still_served_under_its_own_id(tmp_path):
    """`aff_delta` has no split, and dropping it from serving would be [210] in reverse."""
    service = _service(tmp_path, )
    service.models = ("pocket_preorg", "aff_delta", "lig_anchor")
    served = [sid for _, sid in service._served_ids()]
    assert "aff_delta" in served and "lig_anchor" in served


def test_a_per_model_config_value_is_read_for_the_property_then_for_its_model(tmp_path):
    """**Both lookup orders are wrong alone, which is why the fallback is a named helper.**

    Reading only the served id makes `seed_prior: {pocket_preorg: true}` seed NOTHING -- the
    cold start again, from a config that looks right. Reading only the trained id makes a
    per-property override impossible.
    """
    service = _service(tmp_path)
    cfg = {"pocket_preorg": 20, "pocket_preorg.ligand_rmsf": 5}
    assert service._per_model(cfg, "pocket_preorg", "pocket_preorg.ligand_rmsf", 99) == 5
    assert service._per_model(cfg, "pocket_preorg", "pocket_preorg.preorg_rmsd", 99) == 20
    assert service._per_model({}, "pocket_preorg", "pocket_preorg.preorg_rmsd", 99) == 99


def test_the_scorer_the_design_spec_names_is_answerable_though_nothing_binds_it(
        tmp_path, monkeypatch):
    """**The defect job `25392277` found, and it ended a leg on cycle one** (S1b).

    `AsdController._scorer_is_gone` asks `scorer_available(scorer_model)`, and `scorer_model`
    is read off the DESIGN SPEC -- which names `pocket_preorg`, the model the chain scores
    against. Since R2b nothing is bound under that id, so the honest-sounding answer was
    False, item 175's guard concluded the arm had lost its scorer, and the campaign ended
    immediately **with both streams healthy and both priors promoted**.

    The guard was right and the question was stale, which is why the fix is here and not
    there: a model is several bindings now, and `serving` is what knows that.
    """
    _stub_rome(monkeypatch, _FakeManager())
    service = _service(tmp_path)

    async def go():
        await service.start(object())
        assert service.serving(MODEL_B_TRAINED), (
            "the id the design spec names must answer, or a campaign ends on cycle one"
        )
        for sid in __import__("asteer.promotion", fromlist=["x"]).promotable_ids(
                MODEL_B_TRAINED):
            assert service.serving(sid)
        await service.stop()
        assert not service.serving(MODEL_B_TRAINED)

    asyncio.run(go())


def test_a_half_bound_model_is_not_answerable(tmp_path, monkeypatch):
    """**EVERY served id, not any.** A design round asks for all of them and refuses if one is
    missing, so a model half-bound cannot finish a round -- the state item 175 ends a campaign
    on, and the one case where returning True would spend an allocation discovering it."""
    from asteer.promotion import promotable_ids

    _stub_rome(monkeypatch, _FakeManager())
    service = _service(tmp_path)

    async def go():
        await service.start(object())
        service._bound.discard(promotable_ids(MODEL_B_TRAINED)[0])
        assert not service.serving(MODEL_B_TRAINED)
        await service.stop()

    asyncio.run(go())
