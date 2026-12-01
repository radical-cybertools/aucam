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
                "design_dir": str(out),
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


def _run(tmp_path: Path, seen: list[dict], **policy_kw):
    corpus, runs, ckpt = tmp_path / "corpus", tmp_path / "runs", tmp_path / "ckpt"
    design, label = _stubs(corpus, runs, seen)
    kw = {
        "design_in_flight": 2,
        "min_records": 3,
        "trial_n": 2,
        "goal_promotions": 1,
        "max_train_launches": 2,
        **policy_kw,
    }
    policy = asd_controller.AsdPolicy(**kw)
    train = asd_workflows.make_train_block(
        str(corpus), str(ckpt), impl="fake", min_records=3, train_seconds=0.0, gpus=0
    )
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
            spending={"cpu_hours": 50.0},
        ),
        controller=controller,
        workflows=[wf("design", design), wf("label", label), wf("train", train)],
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
    )
    outcome = asyncio.run(asyncio.wait_for(CampaignManager().run(spec), timeout=60.0))
    return outcome, controller


def test_a_candidate_is_trialled_and_promoted_when_it_designs_better(tmp_path):
    seen: list[dict] = []
    outcome, controller = _run(tmp_path, seen)

    assert outcome.goal_reached and outcome.exit_reason == "goals_satisfied"
    assert controller.promotions == 1 and controller.rejected == 0
    # The trial ran the candidate, and only the candidate.
    trial = [d for d in seen if d["tag"] == "trial"]
    assert len(trial) == 2 and {d["version"] for d in trial} == {1}
    # Collecting designs before it ran the base model.
    assert {d["version"] for d in seen if d["tag"] == "collect"} == {0}
    # The promoted model is the trialled one, and the bar was the trial's own mean.
    assert controller.current_model["version"] == 1
    assert controller.baseline == 0.7
    # The round consumed the records it trained on, and only those: labels that
    # landed while it ran (the trial's own among them) are left for the next one.
    corpus = str(tmp_path / "corpus")
    used = records.consumed_ids(corpus)
    assert len(used) == 3
    assert not used & {str(r["id"]) for r in records.unconsumed(corpus)}


def test_a_promoted_model_reaches_designs_launched_afterwards(tmp_path):
    """The sticky message: a design launched after the promotion gets it in context."""
    seen: list[dict] = []
    outcome, controller = _run(tmp_path, seen, goal_promotions=2, max_train_launches=3)

    assert controller.promotions == 2, controller.get_summary()
    assert outcome.goal_reached
    # After the first promotion, collecting designs run v1 without being told again.
    assert any(d["tag"] == "collect" and d["version"] == 1 for d in seen)
    # And the second candidate was trialled on top of it.
    assert any(d["tag"] == "trial" and d["version"] == 2 for d in seen)


def test_a_candidate_under_the_target_is_rejected(tmp_path):
    """An absolute bar nothing can clear: the candidate is discarded, not promoted."""
    seen: list[dict] = []
    outcome, controller = _run(tmp_path, seen, target_score=0.99, max_train_launches=1)

    assert controller.promotions == 0 and controller.rejected == 1
    assert not outcome.goal_reached
    assert controller.current_model is None
    assert outcome.exit_reason == "controller_terminate"


# ── The label wiring, refused at load (backlog 112) ──────────────────────────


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
            spending_limit={"gpu_hours": 8.1, "cpu_hours": 4.0},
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
    assert "0.5" in message and "8.1" in message and "md_label" in message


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


def test_the_shipped_campaign_config_is_refused_on_its_score_key():
    """The bug, as a test over the real files. `campaign.yaml`'s `score_key` is left
    wrong on purpose until the user chooses the quantity (112), so the loader refusing it
    IS the fix - it was failing silently before, one warning per label."""

    campaigns = _impress_campaigns()
    if campaigns is None:
        pytest.skip("IMPRESS/agent is not beside this checkout")
    cfg = yaml.safe_load(
        (ASD / "campaign_configs" / "campaign.yaml").read_text()
    )
    assert cfg["label_input_param"] == "md_label.design_dir", "the stage half is fixed"
    with pytest.raises(asd_workflows.LabelWiringError) as exc:
        asd_workflows.validate_label_wiring(
            str(campaigns / "asd-labels-md.yaml"),
            input_param=cfg["label_input_param"],
            score_key=cfg["score_key"],
        )
    assert "complex_plddt" in str(exc.value)


# ── The promotion comparison, in the score's own direction ───────────────────


def _judged(direction: str, baseline: float, trial: list[float], **policy_kw):
    """`_judge` alone, with a baseline and a trial mean put there by hand."""
    policy = asd_controller.AsdPolicy(score_direction=direction, **policy_kw)
    c = asd_controller.AsdController(policy)
    c.baseline, c.trial_scores = baseline, list(trial)
    c.candidate = {"path": "ckpt", "version": 2}
    res = SimpleNamespace(messages=[], launch_requests=[], terminate=False)
    c._judge(res)
    return c


def test_a_minimize_label_promotes_the_lower_trial_mean():
    """Every objective in both label specs is `direction: minimize`, and this promoted
    on `got >= bar` - so a candidate that made designs WORSE was promoted (112)."""
    better = _judged("minimize", baseline=1.0, trial=[0.8, 0.8])
    assert better.promotions == 1 and better.baseline == 0.8

    worse = _judged("minimize", baseline=1.0, trial=[1.2, 1.2])
    assert worse.promotions == 0 and worse.rejected == 1


def test_the_same_trial_goes_the_other_way_under_maximize():
    """The default, and what the code did before: nothing changes for a maximize score."""
    assert _judged("maximize", baseline=1.0, trial=[1.2, 1.2]).promotions == 1
    assert _judged("maximize", baseline=1.0, trial=[0.8, 0.8]).rejected == 1


def test_a_minimize_margin_demands_rather_than_concedes():
    """The margin is a DEMAND. Added to a minimize baseline it would promote anything
    worse by less than the margin, which is the second half of the same defect."""
    equal = _judged("minimize", baseline=1.0, trial=[1.0], promote_margin=0.1)
    assert equal.rejected == 1, "equal to the baseline does not clear a demanded margin"
    assert _judged("minimize", baseline=1.0, trial=[0.85], promote_margin=0.1).promotions == 1


def test_an_absolute_target_is_compared_in_the_scores_direction():
    assert _judged("minimize", baseline=None, trial=[0.4], target_score=0.5).promotions == 1
    assert _judged("minimize", baseline=None, trial=[0.6], target_score=0.5).rejected == 1
