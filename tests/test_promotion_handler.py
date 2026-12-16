"""EIII.2 — the controller promotes through the registry, or it does not promote.

**What this file is really about is the difference between two sentences.**
`AsdController._judge` says "promoted" when it has appended a sticky message carrying a
checkpoint path. `SteeringController._judge` says it when `asteer.registry` has moved
`models/<model_id>/promoted`, from a `PromotionDecision` whose id the promoted manifest
records. Only the second is CON-6, and before this episode the project had no code path that
produced it outside `asteer/tests/m1/`.

**Nothing here mocks the gate or the registry.** Each test writes real manifests into a real
registry and reads the real pointer back, because the thing under test is the wiring between
three pieces that each already work: `asteer.promotion.decide`, `ModelRegistry.promote`, and
the phase machine's trial verdict. A fake for any of them would test the fake.

The three outcomes are reachable by changing ONE number per manifest, and each test says which
and why that number is the one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from aucam import PolicyResult

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
if str(ASD) not in sys.path:
    sys.path.insert(0, str(ASD))

import steering  # noqa: E402
from steering import SteeringController  # noqa: E402

import workflows as asd_workflows  # noqa: E402
from controller import AsdController, AsdPolicy  # noqa: E402

asteer_contracts = pytest.importorskip("asteer.contracts")
asteer_registry = pytest.importorskip("asteer.registry")
ModelManifest = asteer_contracts.ModelManifest
ModelRegistry = asteer_registry.ModelRegistry

#: **The id a promotion is judged under since R2b** (S1b). This was `pocket_preorg`, the
#: TRAINED id, and the controller now expands that to the per-property ids it publishes under
#: -- so a registry primed under the trained id holds a version nothing will ever judge, and
#: every outcome here read `insufficient_evidence`. That is production's behaviour, measured by
#: job `25392451`; these tests are about the handler's OUTCOMES, so they name an id that
#: actually carries a manifest. The expansion itself is tested in `test_steering_seam.py`.
from asteer.promotion import promotable_ids as _promotable_ids  # noqa: E402

MODEL = _promotable_ids("pocket_preorg")[0]


def _manifest(version: int = 1, **over) -> ModelManifest:
    """A Model B manifest `DEFAULT_BARS` passes, and the numbers that make it pass.

    12 held-out points over 5 groups clears `min_holdout_n` 8 and `min_holdout_groups` 4; a
    calibration of 1.0 is inside (0.1, 5.0); `logo_r2` 0.42 is positive. `featuriser` and
    `trained_on` are Model B's own because the gate refuses a stand-in featuriser and a
    substitute target BEFORE it looks at accuracy -- so a test that got either wrong would be
    exercising a name rule while believing it was exercising an accuracy one.
    """
    kw = {
        "model_id": MODEL,
        "version": version,
        "trained_at": "2026-12-02T00:00:00Z",
        "git_sha": "0" * 40,
        "corpus_size": 40,
        "featuriser": "pocket-geom-1",
        "trained_on": "preorg_rmsd",
        "holdout_n": 12,
        "n_holdout_groups": 5,
        "nll": -1.2,
        "calibration": 1.0,
        "logo_r2": 0.42,
        "min_holdout_n": 8,
        "min_effect_size": 0.0,
    }
    kw.update(over)
    return ModelManifest(**kw)


def _registry(tmp_path: Path, *manifests: ModelManifest) -> tuple[ModelRegistry, str]:
    root = tmp_path / "registry"
    reg = ModelRegistry(root)
    for m in manifests or (_manifest(),):
        reg.publish(m)
    return reg, str(root)


def _ctrl(root: str, *, scores: list[float], model_id: str = MODEL, **policy):
    """A controller with labels behind it and a registry in front of it.

    `scores` are the label scores of designs run under the currently promoted model. **They do
    not bear on the judgement** since backlog 127 -- there is no trial, so the gate decides
    alone -- and they are set because they are what the record carries as context, and because
    the baseline a promotion resets has to have come from somewhere.
    """
    # `surrogates` is narrowed to the one model under test: `AsdPolicy` declares all three by
    # default (one resident workflow each, backlog 127 option 3), so the handler judges three
    # unless told otherwise -- and a test about one model wants one record.
    kw = {"score_direction": "minimize", "registry_root": root, "model_id": model_id,
          "surrogates": (model_id,)}
    kw.update(policy)
    ctrl = SteeringController(AsdPolicy(**kw))
    ctrl.scores = list(scores)
    ctrl.labels_written = len(scores)
    return ctrl


def _judged(ctrl) -> tuple[PolicyResult, dict]:
    res = PolicyResult()
    ctrl.judge_promotion(res)
    return res, ctrl.promotion_decisions[-1]


# ---------------------------------------------------------------------------
# the three outcomes, one test each
# ---------------------------------------------------------------------------


def test_a_version_that_passes_everything_is_promoted_and_the_pointer_is_the_proof(tmp_path):
    reg, root = _registry(tmp_path)
    ctrl = _ctrl(root, scores=[0.4, 0.5])
    res, record = _judged(ctrl)

    assert record["outcome"] == "promote"
    assert ctrl.promotions == 1 and ctrl.rejected == 0
    promoted = reg.promoted(MODEL)
    assert promoted is not None and promoted.version == 1
    # The manifest names the decision that moved the pointer. Without this a pointer is a
    # directory name with no account of why, which is the half of a crash that is not
    # recoverable (`ModelRegistry.promote`'s own docstring).
    assert reg.read_manifest(MODEL, 1).promoting_decision_id == record["decision_id"]
    # The baseline is the mean the OUTGOING model earned, and the window resets: mixing
    # designs from two models into one mean is how a campaign reports an improvement nobody
    # made.
    assert ctrl.baseline == pytest.approx(0.45)
    assert ctrl.scores == []


def test_a_version_the_gate_holds_is_not_promoted_and_is_counted_against_the_trainer(tmp_path):
    """`logo_r2` <= 0 is the one number Model B's only real training run actually produced.

    Job `24414064` published **-0.19** -- worse than predicting the campaign mean -- and it was
    read by nothing and recorded as a result. That is the measurement J5 exists because of, and
    HOLD is the outcome it has to produce.
    """
    reg, root = _registry(tmp_path, _manifest(logo_r2=-0.19))
    ctrl = _ctrl(root, scores=[0.4, 0.5])
    res, record = _judged(ctrl)

    assert record["outcome"] == "hold"
    assert record["rule"] == "logo_r2_not_positive"
    assert ctrl.promotions == 0
    assert ctrl.rejected == 1, "a version that was judged and found wanting is the trainer's"
    assert reg.promoted(MODEL) is None, "the pointer moved on a HOLD"
    assert not res.messages


def test_a_thin_holdout_is_insufficient_evidence_and_is_not_counted_as_a_failure(tmp_path):
    """The middle outcome, which EIII.2's plan calls "the whole episode".

    A two-outcome gate has to call a 4-point holdout either a pass or a failure and both are
    lies. So: no promotion, `rejected` does not move, and the version stays published and
    unpromoted to be judged again when the corpus is larger.
    """
    reg, root = _registry(tmp_path, _manifest(holdout_n=4, min_holdout_n=4))
    ctrl = _ctrl(root, scores=[0.4, 0.5])
    res, record = _judged(ctrl)

    assert record["outcome"] == "insufficient_evidence"
    assert record["rule"] == "holdout_too_small"
    assert ctrl.promotions == 0
    assert ctrl.rejected == 0, "insufficient evidence is not a failure (CON-13)"
    assert reg.promoted(MODEL) is None
    assert 1 in reg.versions(MODEL), "the version is still published, only unpromoted"
    # The floor the gate used is the CAMPAIGN's 8, not the manifest's 4: a version cannot buy
    # a promotion by declaring a low bar.
    assert record["evidence"]["holdout_n"] == 4


# ---------------------------------------------------------------------------
# the decline, which is the only judgement this episode's agent can make
# ---------------------------------------------------------------------------


# ~~test_a_passing_version_whose_trial_got_worse_is_declined_with_both_numbers~~
# ~~test_the_gate_runs_even_when_the_trial_already_fell_short~~
#
# **Retired 2026-12-02 by backlog 127**, one episode after they were written, and it is worth
# saying why rather than quietly dropping them. They pinned the decline -- the gate passes on
# held-out metrics, this campaign's own designs do not improve, so the controller holds a
# version that passes. That required a TRIAL: designs run with the candidate before it is
# promoted. `streams.load_promoted` serves the version the pointer names and refuses to serve
# the newest published instead, so an unpromoted candidate cannot reach a design at all, and
# the trial could not exist. The held-out evidence is the whole pre-promotion judgement, which
# is what CON-13 says it is.
#
# The mean score under the PROMOTED model is still recorded beside every judgement, and is
# deliberately not a bar: it says how the model being replaced has been doing, so declining a
# candidate on it would be scoring the incumbent's designs against the challenger.


def test_the_gate_decides_alone_with_no_in_vivo_evidence_at_all(tmp_path):
    """A controller that has labelled nothing still promotes what the gate passes.

    Which is the whole of backlog 127's half of this: the manifest is the evidence, and a
    campaign with an empty corpus is not a reason to hold a version somebody else trained.
    """
    reg, root = _registry(tmp_path)
    ctrl = _ctrl(root, scores=[])
    _res, record = _judged(ctrl)
    assert record["outcome"] == "promote"
    assert record["mean_score_under_promoted"] is None
    assert record["labels_written"] == 0
    assert reg.promoted(MODEL).version == 1


def test_a_campaign_whose_own_designs_got_worse_still_promotes(tmp_path):
    """The decline's absence, asserted rather than left as a gap in the suite.

    `score_direction` is minimize and the baseline is 0.30, so a mean of 0.80 is worse -- and
    it changes nothing, because those designs were made by the model being replaced.
    """
    reg, root = _registry(tmp_path)
    ctrl = _ctrl(root, scores=[0.8, 0.8])
    ctrl.baseline = 0.30
    _res, record = _judged(ctrl)
    assert record["outcome"] == "promote"
    assert record["mean_score_under_promoted"] == pytest.approx(0.80)
    assert reg.promoted(MODEL).version == 1


# ---------------------------------------------------------------------------
# what the message may carry
# ---------------------------------------------------------------------------


def test_the_promoting_message_carries_a_model_id_and_a_version_and_nothing_else(tmp_path):
    """CON-6's other half. A payload with a path lets a consumer load weights the controller
    never approved, so the keys are asserted EXACTLY rather than checked for absence of
    'path' -- an exact set is the assertion that survives somebody adding a field."""
    _reg, root = _registry(tmp_path)
    ctrl = _ctrl(root, scores=[0.4])
    res, _record = _judged(ctrl)

    assert len(res.messages) == 1
    msg = res.messages[0]
    assert msg.name == steering.model_message_name(MODEL) == f"model.{MODEL}"
    assert msg.sticky is True
    assert set(msg.payload) == {"model_id", "version"}
    assert msg.payload == {"model_id": MODEL, "version": 1}


def test_the_consumer_refuses_a_promotion_payload_that_smuggles_a_path():
    """The receiving half, because a rule enforced only by the sender is a convention."""
    with pytest.raises(ValueError, match="never handed over as a filesystem path"):
        asd_workflows.apply_model(None, {"model_id": MODEL, "version": 1, "path": "/w.pt"})


def test_a_trial_candidate_still_arrives_as_a_path_and_that_is_not_a_violation():
    """A trial runs designs with a checkpoint BEFORE anything is promoted, so there is no
    promoted version to resolve and the path is the only handle that exists. The asymmetry is
    the point: `model_id` is what makes a payload a promotion."""
    assert asd_workflows.apply_model(None, {"path": "/c.json", "version": 3}) == "3"


def test_the_consumer_finds_the_announcement_under_any_model_name():
    """Stickiness is per name, so the controller sends `model.<id>` -- and a consumer matching
    only the bare `"model"` would receive nothing from the controller that passes CON-6, which
    is the quietest possible way to ship a message."""
    assert asd_workflows.is_model_message("model")
    assert asd_workflows.is_model_message("model.pocket_preorg")
    assert not asd_workflows.is_model_message("modelling")
    assert asd_workflows.promoted_message(
        {"other": 1, "model.aff_delta": {"model_id": "aff_delta", "version": 2}}
    ) == {"model_id": "aff_delta", "version": 2}
    assert asd_workflows.promoted_message(None) is None
    assert asd_workflows.promoted_message({"nothing": {"a": 1}}) is None


# ---------------------------------------------------------------------------
# the registry's own refusals, and the absence of one
# ---------------------------------------------------------------------------


def test_an_empty_registry_is_insufficient_evidence_rather_than_a_crash(tmp_path):
    """The state the shipped campaign is in. `make_train_block` reports a checkpoint path and
    never builds a `ModelManifest`, so until backlog 127 lands there is nothing to judge --
    and a controller whose job is to keep deciding records that and carries on."""
    root = str(tmp_path / "registry")
    ctrl = _ctrl(root, scores=[0.4])
    res, record = _judged(ctrl)
    assert (record["outcome"], record["rule"]) == ("insufficient_evidence",
                                                   "no_published_version")
    assert ctrl.rejected == 0 and not res.messages


def test_an_unconfigured_handler_says_so_instead_of_promoting(tmp_path):
    ctrl = _ctrl("", scores=[0.4], model_id="")
    _res, record = _judged(ctrl)
    assert record["rule"] == "handler_not_configured"
    assert ctrl.promotions == 0 and ctrl.rejected == 0


def test_a_model_the_gate_does_not_know_is_refused_by_name(tmp_path):
    _reg, root = _registry(tmp_path)
    ctrl = _ctrl(root, scores=[0.4], model_id="not_a_model")
    _res, record = _judged(ctrl)
    assert record["rule"] == "model_unknown_to_the_gate"


def test_promoting_the_already_promoted_version_changes_nothing(tmp_path):
    reg, root = _registry(tmp_path)
    ctrl = _ctrl(root, scores=[0.4])
    _judged(ctrl)
    assert ctrl.promotions == 1

    ctrl.trial_scores, ctrl.trial_resolved = [0.3], 1
    _res, record = _judged(ctrl)
    assert record["rule"] == "already_promoted"
    assert ctrl.promotions == 1, "a second judgement of the same version promoted again"
    assert ctrl.rejected == 0, "there was nothing new to judge, so nobody failed"
    assert reg.promoted(MODEL).version == 1


def test_a_version_replacing_a_parent_with_no_declared_effect_floor_is_refused(tmp_path):
    """EIII.2's criterion 6, at the layer that can hold it.

    The plan says the gate "refuses a manifest that omits them". It does not: `_effect_floor`
    takes the stricter of the version's floor and the campaign's, and `PromotionBars
    .min_effect_size` is deliberately `None` because an honest floor is a noise floor and the
    noise floor is what J1 and J2 measure. With both `None` the effect-size rule never fires,
    so a candidate that improves on its parent by nothing measurable would be promoted with
    the one number meant to stop it never compared. The campaign refuses instead -- and as
    INSUFFICIENT_EVIDENCE, because nobody said how big an improvement has to be.
    """
    _reg, root = _registry(
        tmp_path,
        _manifest(version=1),
        _manifest(version=2, parent_version=1, min_effect_size=None),
    )
    ctrl = _ctrl(root, scores=[0.4])
    _res, record = _judged(ctrl)
    assert (record["outcome"], record["rule"]) == ("insufficient_evidence",
                                                   "effect_floor_undeclared")
    assert ctrl.rejected == 0


def test_a_declared_effect_floor_against_a_parent_promotes(tmp_path):
    """The other side of the same rule, so the refusal above is about the omission and not
    about having a parent at all."""
    reg, root = _registry(
        tmp_path,
        _manifest(version=1),
        _manifest(version=2, parent_version=1, min_effect_size=0.0),
    )
    ctrl = _ctrl(root, scores=[0.4])
    _res, record = _judged(ctrl)
    assert record["outcome"] == "promote"
    assert reg.promoted(MODEL).version == 2
    assert record["from_version"] is None, "nothing was promoted before, so there is no from"


# ---------------------------------------------------------------------------
# the base machine, unmoved
# ---------------------------------------------------------------------------


# ~~test_the_phase_machine_still_promotes_by_its_own_rule~~
# ~~test_the_trial_verdict_moved_without_changing_what_it_computes~~
#
# **Retired 2026-12-02 by backlog 127.** The first pinned that `AsdController._judge` still
# handed a design a checkpoint path -- the thing CON-6 says is not a promotion -- as the way to
# keep the two classes distinguishable while 117's decision 1 was outstanding. That decision is
# now carried out: `_judge` and `_trial_verdict` are gone, and the base class promotes nothing
# at all. The second pinned 112's direction arithmetic, which moved into the gate's effect-size
# rule; see the note in `test_asd_campaign.py`.


def test_the_base_class_promotes_nothing_and_the_subclass_is_the_only_one_that_does(tmp_path):
    """What is left of the distinction, and it is cleaner than it was: one promotion rule.

    A second rule in the base was a second answer to "what is promoted", which is the exact
    ambiguity CON-6 removes -- so the hook is empty there rather than wrong there.
    """
    base = AsdController(AsdPolicy(score_direction="minimize"))
    res = PolicyResult()
    base.judge_promotion(res)
    assert not res.messages and base.promotions == 0
    assert not hasattr(base, "promotion_decisions")

    _reg, root = _registry(tmp_path)
    ctrl = _ctrl(root, scores=[0.4])
    promoted, _record = _judged(ctrl)
    assert len(promoted.messages) == 1


def test_a_retired_policy_knob_is_refused_rather_than_ignored():
    """A declared knob that decides nothing is the defect this project refuses, so the five
    the trial needed are removed from `AsdPolicy` and a config keeping one fails loudly."""
    for knob in ("trial_n", "min_records", "max_train_launches", "target_score",
                 "promote_margin"):
        with pytest.raises(TypeError, match=knob):
            AsdPolicy(**{knob: 1})


def test_the_handler_judges_a_state_once_and_not_once_per_cycle(tmp_path):
    """It runs every policy cycle, because publication happens in another process and the
    registry is the only channel. So the record would be a log without this."""
    _reg, root = _registry(tmp_path)
    ctrl = _ctrl(root, scores=[0.4])
    res = PolicyResult()
    for _ in range(5):
        ctrl.judge_promotion(res)
    outcomes = [r["outcome"] for r in ctrl.promotion_decisions]
    assert outcomes == ["promote", "insufficient_evidence"], outcomes
    assert ctrl.promotion_decisions[-1]["rule"] == "already_promoted"
    assert ctrl.promotions == 1


# ---------------------------------------------------------------------------
# the config, refused at load
# ---------------------------------------------------------------------------
#
# AT LOAD AND NOWHERE ELSE, for backlog 112's reason: a campaign that discovers it cannot
# promote once an allocation exists designs, labels and trains to the wall and promotes
# nothing. 112 was four wirings wrong in four ways and every one of them surfaced as a
# per-label warning.


def _promotion_policy(cfg: dict, run_root: str = "/run") -> dict:
    import importlib.util

    path = ASD / "run_campaign.py"
    spec = importlib.util.spec_from_file_location("asd_run_campaign_for_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod._promotion_policy(cfg, run_root)


def test_a_config_with_no_promotion_block_is_refused():
    """~~The honest default for a campaign whose training round publishes no manifest.~~

    Struck 2026-12-02: the block was optional for one episode, while the campaign still had a
    training round that published checkpoints. Backlog 127 removed the round, so promoting is
    the only thing this controller does with a model and a config that cannot name one is a
    campaign that will design, label and promote nothing -- 112's failure wearing a hat.
    """
    with pytest.raises(ValueError, match="no `promotion` block"):
        _promotion_policy({})


def test_a_promotion_block_without_a_model_id_is_refused():
    with pytest.raises(ValueError, match="no default that could be right"):
        _promotion_policy({"promotion": {"registry_root": "/r"}})


def test_a_model_id_the_gate_does_not_know_is_refused_with_both_lists():
    with pytest.raises(ValueError) as exc:
        _promotion_policy({"promotion": {"model_id": "preorg"}})
    assert "preorg" in str(exc.value) and "pocket_preorg" in str(exc.value)


def test_the_registry_root_defaults_under_the_run_root():
    got = _promotion_policy({"promotion": {"model_id": MODEL}}, run_root="/runs/x")
    assert got == {"registry_root": "/runs/x/registry", "model_id": MODEL}


def test_a_stated_registry_root_wins():
    got = _promotion_policy(
        {"promotion": {"model_id": MODEL, "registry_root": "/shared/reg"}}, run_root="/runs/x")
    assert got["registry_root"] == "/shared/reg"
