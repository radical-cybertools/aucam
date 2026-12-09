"""The ASD prototype campaign: design -> label -> fine-tune -> trial -> promote.

Runs the real controller and the real training block (`impl="fake"`, so no ROME
and no Dragon) over stub design and label blocks, which stand in for the two
IMPRESS-A campaigns: a design's score improves with the model version it ran
with, which is what makes a trial either clear its bar or not.

What this pins is the part that is ours to get right — when a round is launched,
what a candidate has to prove before it is promoted, and that a promoted model
reaches both the trial designs (per launch) and every design launched afterwards
(the sticky message).
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from src.aucam import CampaignBudget, CampaignManager, CampaignSpec, WorkflowConfig

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
sys.path.insert(0, str(ASD))  # `workflows` imports `records`, as the campaign does


def _load(name: str, filename: str):
    """Load a campaign module under its own name (two campaigns own a controller.py)."""
    spec = importlib.util.spec_from_file_location(name, ASD / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


asd_controller = _load("asd_controller", "controller.py")
asd_workflows = _load("asd_workflows", "workflows.py")
records = sys.modules["records"]


def _stubs(corpus: Path, runs: Path, seen: list[dict]):
    """A design that remembers which model it ran with, and a label that scores it."""

    async def design(reporter, context=None, flow=None) -> None:
        ctx = context or {}
        # A trial candidate comes per launch; a promoted model in context["messages"].
        model = ctx.get("model") or (ctx.get("messages") or {}).get("model")
        version = int((model or {}).get("version") or 0)
        out = runs / f"design-{uuid.uuid4().hex[:8]}"
        out.mkdir(parents=True, exist_ok=True)
        seen.append({"tag": ctx.get("tag", "collect"), "version": version})
        await reporter.emit(
            score=1.0,
            metrics={
                "tag": ctx.get("tag", "collect"),
                # THE REPORT SHAPE SINCE BACKLOG 141. A design launch produces many
                # designs and `md_label` measures one, so the launch names which of its
                # own designs it is asking to have measured -- `select_designs` in a real
                # one -- and the controller fans out one label apiece. Reporting the run
                # root as `design_dir` is what made every label task raise `ProtocolFailed`.
                "design_run_dir": str(out),
                "designs": [{"design_dir": str(out), "node_id": "n1"}],
                "model_version": version,
                "cpu_hours": 0.001,
            },
        )

    async def label(reporter, context=None, flow=None) -> None:
        ctx = context or {}
        version = int(ctx.get("model_version") or 0)
        score = 0.5 + 0.2 * version  # a newer model designs better
        record = records.append(
            str(corpus),
            {
                "id": str(ctx["design_wf"]),
                "score": score,
                "design_dir": ctx.get("design_dir"),
                "model_version": version,
            },
        )
        await reporter.emit(
            score=score,
            metrics={
                "tag": ctx.get("tag", "collect"),
                "score": score,
                "record_id": record["id"],
                "cpu_hours": 0.001,
            },
        )

    return design, label


def _run(tmp_path: Path, seen: list[dict], *, spending: float = 3.0, **policy_kw):
    corpus, runs = tmp_path / "corpus", tmp_path / "runs"
    design, label = _stubs(corpus, runs, seen)
    kw = {"design_in_flight": 2, "goal_promotions": 1, **policy_kw}
    policy = asd_controller.AsdPolicy(**kw)
    controller = asd_controller.AsdController(policy)

    def wf(name, block):
        return WorkflowConfig(
            name=name,
            block=block,
            launch_on_start=False,
            spending_limit={"cpu_hours": 1.0},
            resources={"cpus": 1},
        )

    spec = CampaignSpec(
        name="asd-test",
        budget=CampaignBudget(
            capacity={"cpus": 8},
            max_concurrent_workflows=4,
            max_concurrency_per_workflow=1,
            # Bounded by SPENDING since backlog 127: `goal_promotions` is the only internal
            # end left and `AsdController` promotes nothing -- `judge_promotion` is an empty
            # hook in the base. So the budget is what stops these runs, as it stops the real
            # one.
            spending={"cpu_hours": spending},
        ),
        controller=controller,
        # TWO workflows: no training round (backlog 127).
        workflows=[wf("design", design), wf("label", label)],
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
    )
    outcome = asyncio.run(asyncio.wait_for(CampaignManager().run(spec), timeout=60.0))
    return outcome, controller


# ~~test_a_candidate_is_trialled_and_promoted_when_it_designs_better~~
# ~~test_a_promoted_model_reaches_designs_launched_afterwards~~
# ~~test_a_candidate_under_the_target_is_rejected~~
#
# **Retired 2026-12-02 by backlog 127**, the user's option 2, and retired rather than adapted
# because all three described a machine that no longer exists: no training round, so no
# candidate; no trial, so nothing to trial it against; no `target_score`, so no bar. The
# promotion they asserted was a sticky message carrying a checkpoint PATH, which CON-6 says is
# not a promotion -- `tests/test_promotion_handler.py` tests promotion now, over a real
# registry pointer.
#
# What they covered and is not lost: a design's output reaching a label launch is the test
# below; the sticky message reaching a design launched afterwards is
# `test_the_consumer_finds_the_announcement_under_any_model_name` in the handler's file. What
# IS lost is the `records.consumed` assertion -- only the retired train block ever wrote that
# file, and the three ROME corpora keep their own `Consumed` sets now (CON-7).


def test_every_design_is_labelled_and_the_corpus_grows(tmp_path):
    """The two workflows this campaign still has, end to end on a real `CampaignManager`.

    One phase: designs are launched up to `design_in_flight`, every finished design is
    labelled, and the run ends on its budget rather than on a launch cap (backlog 127).
    """
    seen: list[dict] = []
    outcome, controller = _run(tmp_path, seen)

    assert outcome.exit_reason != "controller_failed"
    assert controller.labels_written >= 1, outcome.summary
    assert controller.labels_written == len(controller.scores)
    assert {d["tag"] for d in seen} == {"collect"}, "there is no trial tag any more"
    assert len(records.unconsumed(str(tmp_path / "corpus"))) == controller.labels_written
    # The base controller promotes nothing: `judge_promotion` is an empty hook, and the gate
    # and the registry are `SteeringController`'s.
    assert controller.promotions == 0 and controller.current_model is None


def test_the_base_controller_has_no_training_state_left(tmp_path):
    """Asserted over the controller rather than over the spec, because a campaign that
    declared `train` and never launched it would pass a spec check and not this."""
    _outcome, controller = _run(tmp_path, [])
    summary = controller.get_summary()
    assert "train_launches" not in summary and "phase" not in summary
    assert not hasattr(controller, "candidate") and not hasattr(controller, "train_launches")


LABEL_SPEC = """
campaign_id: labels-md-under-test
goal: "Measure preorganisation"
backend: concurrent
backend_config: {workers: 1}
max_cycles: 1
site: {gpu_api: cuda, gpus_per_node: 1}
budget: {gpu_hours: 96.0, cpu_hours: 64.0}
stages: [md_label]
objectives:
  - {name: preorg_rmsd,     direction: minimize}
  - {name: rotamer_entropy, direction: minimize}
  - {name: ligand_rmsf,     direction: minimize}
"""
#: `asd-labels-md.yaml`'s stage and objectives, which is what the refusals are about.
#: Written here rather than read from the sibling checkout so these stay hermetic; the
#: real pair is exercised by `test_the_shipped_campaign_config_is_refused` below, which
#: skips when `IMPRESS/agent` is not beside this repo.


def _label_spec(tmp_path: Path) -> str:
    p = tmp_path / "labels-md.yaml"
    p.write_text(LABEL_SPEC)
    return str(p)


def _impress_campaigns() -> Path | None:
    """`IMPRESS/agent/campaigns/`, if the sibling checkout is where the tracker says."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "IMPRESS" / "agent" / "campaigns"
        if candidate.is_dir():
            return candidate
    return None


def test_a_stage_the_label_spec_does_not_declare_is_refused(tmp_path):
    """`score_designs` exists nowhere in IMPRESS, and `spec.params` would accept it."""

    with pytest.raises(asd_workflows.LabelWiringError) as exc:
        asd_workflows.validate_label_wiring(
            _label_spec(tmp_path),
            input_param="score_designs.input_dir",
            score_key="preorg_rmsd",
        )
    assert "score_designs" in str(exc.value) and "md_label" in str(exc.value)


def test_a_score_key_the_label_chain_cannot_report_is_refused(tmp_path):
    """`complex_plddt` is a DESIGN-chain objective; `digest.best.get` returned None and
    nothing wrote a corpus record."""

    with pytest.raises(asd_workflows.LabelWiringError) as exc:
        asd_workflows.validate_label_wiring(
            _label_spec(tmp_path),
            input_param="md_label.design_dir",
            score_key="complex_plddt",
        )
    assert "complex_plddt" in str(exc.value) and "preorg_rmsd" in str(exc.value)


def test_a_correct_pair_loads_and_hands_back_the_direction(tmp_path):
    """`preorg_rmsd` is used here as *a* valid key, NOT as the campaign's decision:
    which quantity is the design's score is the user's and is open on 112."""
    assert (
        asd_workflows.validate_label_wiring(
            _label_spec(tmp_path),
            input_param="md_label.design_dir",
            score_key="preorg_rmsd",
            spending_limit={"gpu_hours": 20.0, "cpu_hours": 4.0},
        )
        == "minimize"
    )


def test_a_spending_limit_below_a_declared_stage_cost_is_refused(tmp_path):
    """`_narrow_budget` makes the caller's limit the campaign's own budget, so this used
    to fail admission `transient=True` and be retried to the wall."""

    with pytest.raises(asd_workflows.LabelWiringError) as exc:
        asd_workflows.validate_label_wiring(
            _label_spec(tmp_path),
            input_param="md_label.design_dir",
            score_key="preorg_rmsd",
            spending_limit={"gpu_hours": 0.5},
        )
    message = str(exc.value)
    assert "0.5" in message and "1.8" in message and "md_label" in message


def test_a_limit_that_clears_the_cost_but_not_the_interlock_is_also_refused(tmp_path):
    """The one a load check that only COMPARES lets through, and hardware does not.

    `Scrutiny` caps a pattern this site has not run at 10% of the budget still available, and
    `_narrow_budget` has just made this limit that budget -- so 2.0 against a declared 1.8
    passes the comparison, puts the cap at 0.2, and is refused at ADMISSION with
    `transient=True`: retried to the wall. Job 24877098 lost an A100 allocation to exactly
    this, forty seconds and exit 0, which is why the check exists at load.
    """
    with pytest.raises(asd_workflows.LabelWiringError) as exc:
        asd_workflows.validate_label_wiring(
            _label_spec(tmp_path),
            input_param="md_label.design_dir",
            score_key="preorg_rmsd",
            spending_limit={"gpu_hours": 2.0},
        )
    message = str(exc.value)
    assert "interlock" in message and "10%" in message
    assert "18" in message, "the refusal has to name the limit that would work"


def test_a_structure_stage_the_label_spec_does_not_declare_is_refused(tmp_path):
    """Backlog 112's check, applied to the key backlog 167 added.

    A stage name `spec.params` accepts and the graph does not is not discovered until a task
    raises, by which time an allocation exists. A configuration error has to be a load error.
    """
    with pytest.raises(asd_workflows.LabelWiringError) as exc:
        asd_workflows.validate_label_wiring(
            _label_spec(tmp_path),
            input_param="md_label.design_dir",
            structure_param="score_designs.complex_path",
            score_key="preorg_rmsd",
        )
    assert "score_designs" in str(exc.value) and "label_structure_param" in str(exc.value)


def test_a_structure_param_with_no_key_half_is_refused(tmp_path):
    with pytest.raises(asd_workflows.LabelWiringError, match="no '<stage>.<key>' key part"):
        asd_workflows.validate_label_wiring(
            _label_spec(tmp_path),
            input_param="md_label.design_dir",
            structure_param="md_label",
            score_key="preorg_rmsd",
        )


def test_naming_no_structure_param_is_a_configuration_and_not_an_oversight(tmp_path):
    """Left out, the tool resolves the complex from `design_dir` exactly as it always has.

    There is no default that could be right here: a campaign that does not know which of a
    directory's structures it means must not have one invented for it.
    """
    assert asd_workflows.validate_label_wiring(
        _label_spec(tmp_path),
        input_param="md_label.design_dir",
        structure_param="",
        score_key="preorg_rmsd",
        spending_limit={"gpu_hours": 20.0, "cpu_hours": 4.0},
    ) == "minimize"


def test_the_smoke_wiring_still_loads(tmp_path):
    """`campaign_smoke.yaml`'s documented shape: inject nothing, score the digest's own
    scalar. An empty `input_param` skips the stage check and nothing else."""
    assert (
        asd_workflows.validate_label_wiring(
            _label_spec(tmp_path),
            input_param="",
            score_key="progress",
            spending_limit={"cpu_hours": 4.0},
        )
        == "maximize"
    )


def test_the_shipped_campaign_config_loads_and_the_budget_half_names_its_measurement():
    """~~`test_the_shipped_campaign_config_is_still_refused_and_only_on_its_budget`~~ --
    **the refusal is gone, 2026-12-02, and this is the same test pinning the other side.**

    It asserted the `score_key` refusal (`complex_plddt`, a design-chain objective) until 115
    answered that with the declared composite, and then the `label` spending limit of 0.5
    against `md_label`'s declared 8.1 -- **HPC-only**, a figure a Delta run spends against,
    which determination 3 says a laptop may not decide. A Delta session measured it: job
    24877649, four designs x two leg lengths, `md_label` now declares **1.8** and the limit is
    **20.0**.

    The limit is pinned at ten times the cost and not at it, which is the half that is easy to
    get wrong: `_narrow_budget` makes this limit the campaign's own budget and an untrusted
    pattern may spend 10% of a budget, so 1.8 against 1.8 loads and then fails admission.
    """
    campaigns = _impress_campaigns()
    if campaigns is None:
        pytest.skip("IMPRESS/agent is not beside this checkout")
    cfg = yaml.safe_load((ASD / "campaign_configs" / "campaign.yaml").read_text())
    assert cfg["label_input_param"] == "md_label.design_dir", "the stage half is fixed"
    assert cfg["score_key"] == "induced_fit_risk", "the score half is fixed"
    # Backlog 167: WHICH structure of that design is measured. Boltz writes eight models into
    # one directory and the adapter chose between them by `complex_plddt`; a name search would
    # take whichever matched first, which is not a choice anybody made.
    assert cfg["label_structure_param"] == "md_label.complex_path"

    spec = str(campaigns / "asd-labels-md.yaml")
    limit = (cfg["workflows"]["label"] or {})["spending_limit"]
    assert asd_workflows.validate_label_wiring(
        spec,
        input_param=cfg["label_input_param"],
        structure_param=cfg["label_structure_param"],
        score_key=cfg["score_key"],
        composite=cfg["score_composite"],
        spending_limit=limit,
    ) == "minimize", "the shipped config loads; 112's last refusal is answered"

    # Not a round number anybody chose: the measurement, through item 21's 2.25x margin.
    assert limit["gpu_hours"] >= 10.0 * 1.8, (
        "the limit must clear TEN times md_label's declared cost, not merely equal it -- "
        "the interlock caps an unseen pattern at 10% of the budget this limit becomes")

    # Every workflow's limit together must still fit inside the campaign's own spending.
    total = sum(float((w or {}).get("spending_limit", {}).get("gpu_hours", 0.0))
                for w in cfg["workflows"].values())
    assert total <= float(cfg["spending"]["gpu_hours"]), (
        f"the workflow limits sum to {total} GPU-h against a campaign spending of "
        f"{cfg['spending']['gpu_hours']}")


def test_the_shakedown_config_carries_the_SAME_label_wiring_as_production():
    """The rehearsal's wiring is production's, or it rehearses the defect instead of the fix.

    **Found 2026-12-07 in the submitting shell, before an allocation.** Backlog 167 added
    `label_structure_param` to `campaign.yaml` and the test above pins it -- but the thing that
    RUNS on a shakedown is `campaign_shakedown.yaml`, which did not carry it, so `md_label`
    would have been handed `design_dir` alone and refused on boltz's directory exactly as job
    `25064297` did, while the production config said 167 was fixed.

    **The shakedown's standing rule is that it may differ in when to stop, how much to sample
    and what things are called, and in nothing else** -- so the label WIRING keys are compared
    rather than merely required, which is what `test_model_b_prior` already does for the prior
    opt-in: *a rehearsal that skips the cold start rehearses nothing*. The sized-down keys
    (`design_top_k`, `design_in_flight`, `min_labels_per_round`, the spending limits) are
    deliberately NOT compared.
    """
    campaigns = _impress_campaigns()
    if campaigns is None:
        pytest.skip("IMPRESS/agent is not beside this checkout")
    configs = ASD / "campaign_configs"
    prod = yaml.safe_load((configs / "campaign.yaml").read_text())
    shake = yaml.safe_load((configs / "campaign_shakedown.yaml").read_text())

    for key in ("label_input_param", "label_structure_param", "score_key", "score_composite"):
        assert shake.get(key) == prod.get(key), (
            f"campaign_shakedown.yaml's {key} is {shake.get(key)!r} against production's "
            f"{prod.get(key)!r}; the shakedown may size a run down, not rewire it")

    # And it must LOAD against the spec the shakedown actually launches, by the same refusal
    # that guards production (backlog 112): a key that names a stage the spec does not declare
    # is refused here rather than on a node.
    limit = (shake["workflows"]["label"] or {})["spending_limit"]
    assert asd_workflows.validate_label_wiring(
        str(campaigns / "asd-labels-md-shakedown.yaml"),
        input_param=shake["label_input_param"],
        structure_param=shake["label_structure_param"],
        score_key=shake["score_key"],
        composite=shake["score_composite"],
        spending_limit=limit,
    ) == "minimize"


# ── What ends a campaign from the inside (asteer item 131) ───────────────────


def test_the_allocation_is_the_only_internal_end_of_a_production_campaign():
    """`goal_promotions: null` means NO internal goal, however many promotions land.

    **The user's decision, 2026-12-08.** A four-hour pre-production run is spent on label
    volume and cost models; at `goal_promotions: 1` the first trained promotion sets
    `res.terminate` on the same cycle it lands, and the nodes go back with the corpus barely
    started. What ends such a campaign is the allocation, AuCaM's per-workflow spending
    limits, and `_scorer_is_gone` -- and that last one is NOT removed by this, because an arm
    with no scorer has nothing a further launch can do (asteer item 175).
    """
    policy = asd_controller.AsdPolicy()
    assert policy.goal_promotions is None, "the shipped default is no internal goal"

    controller = asd_controller.AsdController(policy)
    assert controller.is_goal_reached() is False
    controller.promotions = 7
    assert controller.is_goal_reached() is False, (
        "seven promotions and still no goal: `None` is the absence of one")

    # The knob still WORKS, which is why it is kept rather than deleted -- and
    # `campaign_smoke.yaml` is the shipped config that exercises it.
    bounded = asd_controller.AsdController(asd_controller.AsdPolicy(goal_promotions=2))
    bounded.promotions = 1
    assert bounded.is_goal_reached() is False
    bounded.promotions = 2
    assert bounded.is_goal_reached() is True


def test_goal_promotions_zero_is_not_how_no_end_is_spelled():
    """`0` reads *already reached*, which is the opposite of what it looks like it says.

    Written as its own test because this is the one way to get the decision exactly backwards
    while believing it was taken: `is_goal_reached` is `>=`, so a campaign declaring zero
    terminates on its first cycle having promoted nothing.
    """
    zero = asd_controller.AsdController(asd_controller.AsdPolicy(goal_promotions=0))
    assert zero.promotions == 0
    assert zero.is_goal_reached() is True


def test_the_two_production_configs_declare_no_internal_goal_and_the_smoke_keeps_one():
    """Read off the shipped files, because the decision lives in them and not in a default.

    The shakedown follows production deliberately: *when to stop* is one of the three things a
    shakedown is permitted to change, but the only end an hour has ever met here is the wall,
    so matching production means the rehearsal rehearses the real end.
    """
    configs = ASD / "campaign_configs"
    for name in ("campaign.yaml", "campaign_shakedown.yaml"):
        cfg = yaml.safe_load((configs / name).read_text())
        assert cfg["policy"]["goal_promotions"] is None, name
        # And it LOADS: a null has to survive into the dataclass, not merely into the dict.
        policy = asd_controller.AsdPolicy(**cfg["policy"])
        assert asd_controller.AsdController(policy).is_goal_reached() is False

    smoke = yaml.safe_load((configs / "campaign_smoke.yaml").read_text())
    assert smoke["policy"]["goal_promotions"] == 1, (
        "the smoke keeps a real value so the knob has a shipped caller")



# ── The promotion comparison, in the score's own direction ───────────────────


# ~~_judged, test_a_minimize_label_promotes_the_lower_trial_mean,
#   test_the_same_trial_goes_the_other_way_under_maximize,
#   test_a_minimize_margin_demands_rather_than_concedes,
#   test_an_absolute_target_is_compared_in_the_scores_direction~~
#
# **Retired 2026-12-02 by backlog 127.** All four drove `AsdController._judge` and
# `_trial_verdict`, and both went with the trial: a promotion is no longer a comparison this
# controller makes.
#
# **The property they pinned is 112's and is not lost.** "Is this version better than the one
# it replaces, in the score's own direction, by a margin that DEMANDS rather than concedes" is
# `asteer.promotion`'s effect-size rule, read off a `ModelManifest` against its parent -- a
# comparison of held-out metrics rather than of two sets of designs, and made before any GPU is
# spent. `asteer/tests/test_promotion_gate.py` is where that lives, and backlog 128 is the
# measurement it is still waiting for.
#
# `score_direction` is still read, and still by this controller: `SteeringController
# ._lineage_ess` negates the score for a `minimize` campaign before exponentiating it, because
# `asteer.fk` up-weights large rewards and the raw score would weight the WORST lineages
# heaviest. `tests/test_steering_seam.py::test_the_ess_reward_carries_the_scores_direction` is
# that test -- the same sign error one layer along.


#: `campaign.yaml`'s declared scale: K4's measured centres, and ranges that are NOT its
#: measured sigmas. See `plans/2026-12-01-composite-score-episode.md`.
SCALE = {
    "preorg_rmsd": {"centre": 0.719, "range": 2.0},
    "rotamer_entropy": {"centre": 0.017, "range": 1.0986},
    "ligand_rmsf": {"centre": 0.491, "range": 1.0},
}
CENTRES = {t: sc["centre"] for t, sc in SCALE.items()}


class _Node:
    """A design node as `_best_composite` reads one: `metric(name) -> value | None`."""

    def __init__(self, **metrics):
        self._m = metrics

    def metric(self, name):
        return self._m.get(name)


def _obs(*nodes):
    return SimpleNamespace(pareto_front=list(nodes), feasible=list(nodes))


def test_at_the_declared_centres_the_composite_is_exactly_one_half():
    """`Bundle.risk`'s own tested property, and the reason the centres are declared: every z
    is 0 at the centre, so the score is sigmoid(0)."""
    assert asd_workflows.composite_score(CENTRES, SCALE) == pytest.approx(0.5)


def test_the_composite_is_bounded_and_worse_is_higher():
    """All three terms are minimised, so a design above every centre is higher risk."""
    worse = {t: sc["centre"] + 2 * sc["range"] for t, sc in SCALE.items()}
    better = {t: sc["centre"] - 2 * sc["range"] for t, sc in SCALE.items()}
    assert asd_workflows.composite_score(worse, SCALE) == pytest.approx(1 / (1 + math.exp(-2)))
    assert asd_workflows.composite_score(better, SCALE) == pytest.approx(1 / (1 + math.exp(2)))
    assert 0.0 < asd_workflows.composite_score(better, SCALE) < 0.5
    assert 0.5 < asd_workflows.composite_score(worse, SCALE) < 1.0


def test_the_noisy_term_cannot_dominate_the_promotion_signal():
    """The measured reason the divisor is a declared range and not the measured sigma.

    K4 measured `rotamer_entropy` at 0.017 nat with sigma 0.018 -- larger than the value, one
    replica of three at exactly 0.000. Under the declared range a whole sigma of that noise
    moves the score by under 0.005; with sigma as the divisor it would move it by ~0.08, which
    is a third of the signal spent on noise.
    """
    noise = {**CENTRES, "rotamer_entropy": CENTRES["rotamer_entropy"] + 0.018}
    moved = abs(asd_workflows.composite_score(noise, SCALE) - 0.5)
    assert moved < 0.005

    as_sigma = {**SCALE, "rotamer_entropy": {"centre": 0.017, "range": 0.018}}
    assert abs(asd_workflows.composite_score(noise, as_sigma) - 0.5) > 0.08


def test_the_composite_is_refused_under_its_name_over_fewer_than_three_terms(tmp_path):
    """Copied from `Bundle.risk`, which refuses the same thing for the same reason."""
    two = {"terms": {k: SCALE[k] for k in ("preorg_rmsd", "ligand_rmsf")}}
    with pytest.raises(asd_workflows.LabelWiringError) as exc:
        asd_workflows.validate_label_wiring(
            _label_spec(tmp_path), input_param="md_label.design_dir",
            score_key="induced_fit_risk", composite=two)
    assert "rotamer_entropy" in str(exc.value) and "meaning between versions" in str(exc.value)


def test_a_composite_term_must_be_an_objective_of_the_label_spec(tmp_path):
    bad = {"terms": {**SCALE, "dg_abfe": {"centre": 0.0, "range": 1.0}}}
    del bad["terms"]["ligand_rmsf"]
    with pytest.raises(asd_workflows.LabelWiringError) as exc:
        asd_workflows.validate_label_wiring(
            _label_spec(tmp_path), input_param="md_label.design_dir",
            score_key="induced_fit_risk", composite=bad)
    # The term-set refusal fires first, which is the stronger statement about the name.
    assert "induced_fit_risk" in str(exc.value)


def test_a_range_of_zero_is_refused_rather_than_divided_by(tmp_path):
    zero = {"terms": {**SCALE, "ligand_rmsf": {"centre": 0.491, "range": 0}}}
    with pytest.raises(asd_workflows.LabelWiringError) as exc:
        asd_workflows.validate_label_wiring(
            _label_spec(tmp_path), input_param="md_label.design_dir",
            score_key="induced_fit_risk", composite=zero)
    assert "not a divisor" in str(exc.value)


def test_the_composite_needs_its_block(tmp_path):
    """It is not an objective of any label spec, so it cannot be read from the digest."""
    with pytest.raises(asd_workflows.LabelWiringError) as exc:
        asd_workflows.validate_label_wiring(
            _label_spec(tmp_path), input_param="md_label.design_dir",
            score_key="induced_fit_risk", composite=None)
    assert "score_composite.terms" in str(exc.value)


def test_the_composite_is_a_risk_so_its_direction_is_minimize(tmp_path):
    assert (
        asd_workflows.validate_label_wiring(
            _label_spec(tmp_path), input_param="md_label.design_dir",
            score_key="induced_fit_risk", composite={"terms": SCALE})
        == "minimize"
    )


def test_the_shipped_composite_block_validates_against_the_real_label_spec():
    """112's score_key line, closed. The config's REMAINING refusal is the budget one,
    whose value is HPC-only -- so this asserts the composite half alone."""
    campaigns = _impress_campaigns()
    if campaigns is None:
        pytest.skip("IMPRESS/agent is not beside this checkout")
    cfg = yaml.safe_load((ASD / "campaign_configs" / "campaign.yaml").read_text())
    assert cfg["score_key"] == "induced_fit_risk"
    assert (
        asd_workflows.validate_label_wiring(
            str(campaigns / "asd-labels-md.yaml"),
            input_param=cfg["label_input_param"],
            score_key=cfg["score_key"],
            composite=cfg["score_composite"],
        )
        == "minimize"
    )


def test_each_node_is_scored_on_its_own_triple_and_never_a_mixture():
    """`digest.best` is per objective INDEPENDENTLY, so on a two-node front its three values
    can come from different designs and their composite would describe no design at all."""
    held = _Node(preorg_rmsd=0.4, rotamer_entropy=0.5, ligand_rmsf=0.3)
    loose = _Node(preorg_rmsd=2.0, rotamer_entropy=0.0, ligand_rmsf=1.6)
    score, terms, zs = asd_workflows._best_composite(_obs(held, loose), {"terms": SCALE})

    assert terms == pytest.approx({"preorg_rmsd": 0.4, "rotamer_entropy": 0.5,
                                   "ligand_rmsf": 0.3})
    assert score == pytest.approx(asd_workflows.composite_score(terms, SCALE))
    # The mixture `digest.best` would have produced -- each term's best, across nodes.
    mixed = {"preorg_rmsd": 0.4, "rotamer_entropy": 0.0, "ligand_rmsf": 0.3}
    assert score != pytest.approx(asd_workflows.composite_score(mixed, SCALE))
    assert set(zs) == set(SCALE)


def test_a_node_missing_a_term_is_not_scored_at_all():
    """A design whose score is unknown must not become a number in the corpus."""
    partial = _Node(preorg_rmsd=0.4, ligand_rmsf=0.3)
    assert asd_workflows._best_composite(_obs(partial), {"terms": SCALE}) == (None, {}, {})
