"""EIII.1 — the outer loop's seam awaits something and decides nothing new.

The claim this file exists to pin is an **equality**, not an absence.  `SteeringController`
subclasses a working four-phase machine, so "the seam takes no decision" cannot mean "it
returns an empty `PolicyResult`" — that would be a regression.  It means: over the same
observation and the same state, the seam's `decide_async` returns what `AsdController`'s
`decide` returns.

The other half is the observation.  Four quantities, each a flat scalar because
`_check_goals` does `obs.get(goal.metric)` and compares with `<=`/`>=`, so a nested dict is
not declarable as a goal.
"""

from __future__ import annotations

import asyncio
import math
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    Goal,
    WorkflowConfig,
)

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
if str(ASD) not in sys.path:
    sys.path.insert(0, str(ASD))

import steering  # noqa: E402

import controller as asd_controller  # noqa: E402
import records  # noqa: E402

AsdController = asd_controller.AsdController
AsdPolicy = asd_controller.AsdPolicy

#: **What a promotion is judged under since R2b.** These fixtures used `pocket_preorg`, the
#: TRAINED id, and the controller now expands it to the per-property ids it publishes under
#: (S1b) -- so a registry primed under the trained id holds a version nothing will ever judge.
#: That is production's behaviour, not a test concession: job `25392451` spent an hour proving
#: it. Tests about the promotion SEAM name a served id; the two above name the trained one on
#: purpose, because the expansion itself is what they check.
from asteer.promotion import promotable_ids as _promotable_ids  # noqa: E402

SERVED_B = _promotable_ids("pocket_preorg")[0]
SteeringController = steering.SteeringController


# ── A scripted observation, and the state a decision is taken from ───────────


def _obs(**over):
    """The shape AuCaM hands a controller, with only the keys `decide` and `observe` read."""
    obs = {
        "queue_snapshot": SimpleNamespace(by_type={}),
        "budget": {"limits": {}, "spent": {}, "in_flight": {}, "burn": {}},
        "running": {},
        "live_reports": {},
        "wf_types": {},
    }
    obs.update(over)
    return obs


def _shape(res):
    """A `PolicyResult` as something two of them can be compared by.

    `LaunchRequest.make` stamps `enqueued_at = time.time()`, so two requests for the same
    launch are never `==`.  Everything a launch actually MEANS is here.
    """
    return (
        [
            (r.workflow_type, r.priority, r.context, r.requester, r.spending_limit, r.resources)
            for r in res.launch_requests
        ],
        dict(res.decisions),
        [(m.to, m.name, m.payload, m.sticky) for m in res.messages],
        res.terminate,
        res.cancel_queued,
    )


def _primed(cls, **policy_kw):
    """A controller mid-campaign: a design waiting to be labelled, a corpus, scores."""
    ctrl = cls(AsdPolicy(design_in_flight=3, **policy_kw))
    ctrl._to_label.append(
        {"tag": "collect", "design_dir": "/tmp/d1", "design_wf": "wf-1", "model_version": 0}
    )
    ctrl.labels_written = 2
    ctrl.scores = [0.2, 0.5, 0.9]
    return ctrl


# ── The seam ──────────────────────────────────────────────────────────────────


def test_the_override_is_the_one_aucam_dispatches_on():
    """AuCaM picks the async path by identity, not by a flag (`campaign.py:2545`)."""
    assert SteeringController.decide_async is not CampaignController.decide_async
    assert AsdController.decide_async is CampaignController.decide_async


def test_the_seam_decides_exactly_what_the_phase_machine_decides():
    obs = _obs()
    plain = _primed(AsdController)
    seam = _primed(SteeringController)
    expected = _shape(plain.decide(obs))
    got = _shape(asyncio.run(seam.decide_async(obs)))
    assert got == expected
    # And it really went through the seam rather than round it.
    assert seam.async_cycles == 1
    assert seam.reasoning == {"status": "ok", "advice": None}


def test_advice_is_recorded_and_never_read():
    """A reasoner that asks for the opposite of the phase machine changes nothing."""

    class _Opinionated(SteeringController):
        async def advise(self, obs):
            return {"cancel_everything": True, "launch": []}

    obs = _obs()
    expected = _shape(_primed(AsdController).decide(obs))
    seam = _primed(_Opinionated)
    assert _shape(asyncio.run(seam.decide_async(obs))) == expected
    assert seam.get_summary()["reasoning"]["advice"]["cancel_everything"] is True


def test_a_slow_reasoner_is_abandoned_inside_the_cycle():
    """The bound is in `decide_async`, so the phase machine still decides this cycle.

    Bounded here and not by `decide_timeout_s` because AuCaM's fallback is
    `CampaignController.decide` — the BASE rules — and `AsdController` declares no
    `LaunchRule`.  Outside the cycle a slow reasoner launches nothing, and goes on
    launching nothing until it returns (`campaign.py:2536-2541`).
    """

    class _Slow(SteeringController):
        async def advise(self, obs):
            await asyncio.sleep(10.0)
            return {"never": "seen"}

    obs = _obs()
    expected = _shape(_primed(AsdController).decide(obs))
    seam = _primed(_Slow, reason_timeout_s=0.01)
    assert _shape(asyncio.run(seam.decide_async(obs))) == expected
    assert seam.reasoning["status"] == "timeout"


def test_a_raising_reasoner_is_recorded_and_the_cycle_continues():
    class _Broken(SteeringController):
        async def advise(self, obs):
            raise RuntimeError("the model is down")

    obs = _obs()
    expected = _shape(_primed(AsdController).decide(obs))
    seam = _primed(_Broken)
    assert _shape(asyncio.run(seam.decide_async(obs))) == expected
    assert seam.reasoning["status"] == "error"
    assert "the model is down" in seam.reasoning["error"]


def test_what_aucams_own_backstop_would_do_instead():
    """Pinned so the reason the bound lives in `decide_async` cannot be forgotten.

    This is the fallback path, called the way `_decide` calls it: the base rules over a
    controller that declares none.  Nothing is launched, and `terminate` is still the
    subclass's goal — which is why it keeps the campaign alive while it stops making
    progress.
    """
    seam = _primed(SteeringController)
    fallback = CampaignController.decide(seam, _obs())
    assert fallback.launch_requests == []
    assert fallback.decisions == {}
    assert fallback.terminate is False
    # The phase machine, by contrast, had a design waiting to be labelled.
    assert _primed(SteeringController).decide(_obs()).launch_requests


# ── The four keys ─────────────────────────────────────────────────────────────

FLAT = (
    "front_size",
    "front_satisfying",
    "model_version",
    # ~~rounds_completed, unconsumed_records~~ -- gone with the training round (backlog 127):
    # this campaign does not train, and "unconsumed" is one `Consumed` set per ROME corpus.
    "labels_written",
    "labelled_designs",
    "lineage_ess",
    "label_budget_remaining",
)


def _observed(ctrl, **over):
    kw = {
        "queue_snapshot": SimpleNamespace(by_type={}),
        "budget": {"limits": {}, "spent": {}, "in_flight": {}, "burn": {}},
        "running": {},
        "live_reports": {},
        "wf_types": {},
    }
    kw.update(over)
    return ctrl.observe(**kw)


def test_every_new_key_is_a_flat_scalar_and_declarable_as_a_goal():
    obs = _observed(_primed(SteeringController))
    for key in FLAT:
        assert key in obs, key
        assert obs[key] is None or isinstance(obs[key], (int, float)), key
        if obs[key] is not None:
            # What `_check_goals` does with it (`campaign.py:2985`).
            assert isinstance(
                Goal("g", key, float(obs[key]), "maximize").satisfied(obs[key]), bool
            )
    # The detail dicts are beside them, and are documented as NOT goal-usable.
    for key in ("front", "surrogate", "lineage"):
        assert isinstance(obs[key], dict), key


def test_a_quantity_the_campaign_cannot_measure_is_none_rather_than_zero():
    """`_check_goals` reads None as unsatisfied; a 0.0 would have claimed a measurement."""
    fresh = SteeringController(AsdPolicy())
    obs = _observed(fresh)
    assert obs["lineage_ess"] is None
    assert obs["model_version"] is None
    assert obs["labelled_designs"] == 0


def test_the_front_view_sums_design_workflows_and_not_label_ones():
    """A label run is an IMPRESS campaign too, with a front over LABEL chains."""
    reports = {
        "d1": SimpleNamespace(metrics={"front_size": 3, "front_satisfying": 1, "best": {"x": 1.0}}),
        "d2": SimpleNamespace(metrics={"front_size": 2, "front_satisfying": 2}),
        "l1": SimpleNamespace(metrics={"front_size": 7, "front_satisfying": 7}),
        "d3": SimpleNamespace(metrics={"score": 0.4}),  # not absorbed a cycle yet
    }
    obs = _observed(
        _primed(SteeringController),
        live_reports=reports,
        wf_types={"d1": "design", "d2": "design", "l1": "label", "d3": "design"},
    )
    assert obs["front_size"] == 5
    assert obs["front_satisfying"] == 3
    assert set(obs["front"]) == {"d1", "d2"}
    assert obs["front"]["d1"]["best"] == {"x": 1.0}


# ── ESS, and the sign that backlog 112 got wrong somewhere else ──────────────


def test_the_ess_reward_carries_the_scores_direction():
    """`weights()` up-weights LARGE r, and `induced_fit_risk` is a risk.

    Feeding the score itself would put the most weight on the worst-pre-organised lineages
    and then report a healthy ESS for a population concentrated on exactly the designs the
    campaign exists to avoid.
    """
    scores = [0.1, 0.5, 0.9]
    low = _primed(SteeringController, score_direction="minimize", fk_lambda=10.0)
    low.scores = list(scores)
    high = _primed(SteeringController, score_direction="maximize", fk_lambda=10.0)
    high.scores = list(scores)

    w_min = _observed(low)["lineage"]["weights"]
    w_max = _observed(high)["lineage"]["weights"]
    assert w_min != w_max
    assert w_min.index(max(w_min)) == 0  # the LOWEST risk carries the most weight
    assert w_max.index(max(w_max)) == 2


def test_a_population_below_the_declared_threshold_gets_no_verdict():
    """None, not False: `ess.report` refuses a threshold above n, and clamping one would
    silently rewrite a declared number."""
    one = _primed(SteeringController)
    one.scores = [0.4]
    lineage = _observed(one)["lineage"]
    assert lineage["n_particles"] == 1
    assert lineage["ess"] == pytest.approx(1.0)
    assert lineage["collapsed"] is None

    two = _primed(SteeringController)
    two.scores = [0.4, 0.6]
    assert _observed(two)["lineage"]["collapsed"] is False


def test_a_threshold_equal_to_the_population_fires_on_any_population_at_all():
    """Why the declared threshold is 1.5 and not the obvious 2.0.

    `collapsed` is `ess < threshold` strictly, so at threshold == n only EXACTLY uniform
    weights escape it.  Two lineages one fifth of the score range apart give ESS 1.99980 and
    would be reported as a collapsed population.  This is what the plan's 2.0 was, caught
    here before it was committed.
    """
    ctrl = _primed(SteeringController, ess_threshold=2.0)
    ctrl.scores = [0.4, 0.6]
    lineage = _observed(ctrl)["lineage"]
    assert lineage["ess"] == pytest.approx(1.9998, abs=1e-4)
    assert lineage["collapsed"] is True, "a threshold at n reports a healthy pair as collapsed"


def test_at_the_declared_lambda_the_collapse_signal_cannot_fire_on_this_score():
    """The figure recorded in the episode, asserted rather than assumed.

    `induced_fit_risk` is a sigmoid, so it is bounded in (0, 1).  At CON-8's lambda = 0.1 a
    population spread over the WHOLE range still has ESS above 0.99 n, so `collapsed` is
    unreachable for any corpus this campaign can produce.  EIII.3 owns lambda; this test is
    what makes changing it a decision rather than an accident.
    """
    ctrl = _primed(SteeringController, score_direction="minimize")  # fk_lambda = 0.1
    ctrl.scores = [0.001, 0.25, 0.5, 0.75, 0.999]
    lineage = _observed(ctrl)["lineage"]
    assert lineage["lam"] == 0.1
    assert lineage["fraction"] > 0.99
    assert lineage["collapsed"] is False


# ── The budget a new label could actually reserve ────────────────────────────


def test_label_budget_remaining_nets_out_the_queue_as_well_as_the_flight():
    """`burn["remaining"]` is limit - spent - in_flight; the queued requests are not in it,
    and each will reserve against the same limit as soon as a slot frees."""
    budget = {
        "limits": {"gpu_hours": 10.0},
        "spent": {"gpu_hours": 4.0},
        "in_flight": {"gpu_hours": 0.0},
        "burn": {"gpu_hours": {"remaining": 6.0, "fraction_left": 0.6, "projected": 9.0}},
    }
    obs = _observed(_primed(SteeringController), budget=budget)
    assert obs["label_budget_remaining"] == pytest.approx(1.0)


def test_a_dimension_the_campaign_does_not_limit_is_infinite_not_zero():
    """`campaign_view` omits an unlimited dimension from `burn` entirely
    (`budget.py:191-192`), and `Goal.satisfied` compares inf correctly either way."""
    obs = _observed(_primed(SteeringController))
    assert obs["label_budget_remaining"] == math.inf
    assert Goal("g", "label_budget_remaining", 1.0, "maximize").satisfied(math.inf) is True
    assert Goal("g", "label_budget_remaining", 1.0, "minimize").satisfied(math.inf) is False


def test_without_the_projection_it_falls_back_to_what_the_ledger_states():
    """A hand-built observation (no `_budget_view` enrichment) still answers."""
    budget = {
        "limits": {"cpu_hours": 8.0},
        "burn": {"cpu_hours": {"remaining": 2.5, "fraction_left": 0.3}},
    }
    obs = _observed(_primed(SteeringController, budget_dimension="cpu_hours"), budget=budget)
    assert obs["label_budget_remaining"] == pytest.approx(2.5)


# ── Against a real campaign ───────────────────────────────────────────────────


def _stubs(corpus: Path, runs: Path, seen: list[dict]):
    async def design(reporter, context=None, flow=None) -> None:
        ctx = context or {}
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
                # What a real design chain's digest carries, and all the controller sees
                # of the front: `CampaignObservation.digest()` drops the nodes.
                "front_size": 2,
                "front_satisfying": 1,
                "cpu_hours": 0.001,
            },
        )

    async def label(reporter, context=None, flow=None) -> None:
        ctx = context or {}
        version = int(ctx.get("model_version") or 0)
        score = 0.5 - 0.2 * version  # a risk: a newer model designs LOWER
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


def _campaign(tmp_path: Path, controller, *, spending: float = 50.0, **spec_kw):
    seen: list[dict] = []
    corpus, runs = tmp_path / "corpus", tmp_path / "runs"
    design, label = _stubs(corpus, runs, seen)

    def wf(name, block):
        return WorkflowConfig(
            name=name,
            block=block,
            launch_on_start=False,
            spending_limit={"cpu_hours": 1.0},
            resources={"cpus": 1},
        )

    spec = CampaignSpec(
        name="asd-steering-test",
        budget=CampaignBudget(
            capacity={"cpus": 8},
            max_concurrent_workflows=4,
            max_concurrency_per_workflow=1,
            spending={"cpu_hours": spending},
        ),
        controller=controller,
        # TWO workflows: this campaign declares no training round (backlog 127).
        workflows=[wf("design", design), wf("label", label)],
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
        **spec_kw,
    )
    outcome = asyncio.run(asyncio.wait_for(CampaignManager().run(spec), timeout=60.0))
    return outcome, seen


def _policy(**over):
    kw = {
        "design_in_flight": 2,
        "goal_promotions": 1,
        "score_direction": "minimize",
        "budget_dimension": "cpu_hours",
        # One surrogate under test, not the three `AsdPolicy` declares by default.
        "surrogates": ("pocket_preorg",),
        **over,
    }
    return AsdPolicy(**kw)


def _publish_promotable(root: Path, model_id: str = "pocket_preorg") -> None:
    """Publish one promotable version into `root`. Split out of `_promotable_registry` so a
    test can decide WHEN the version appears, which matters now that the first successful
    judgement reaches the goal."""
    from asteer.contracts import ModelManifest
    from asteer.registry import ModelRegistry

    ModelRegistry(root).publish(ModelManifest(
        model_id=model_id,
        version=1,
        trained_at="2026-12-02T00:00:00Z",
        git_sha="0" * 40,
        corpus_size=40,
        featuriser="pocket-geom-1",
        trained_on="preorg_rmsd",
        holdout_n=12,
        n_holdout_groups=5,
        nll=-1.2,
        calibration=1.0,
        logo_r2=0.42,
        min_holdout_n=8,
        min_effect_size=0.0,
    ))


def _promotable_registry(tmp_path: Path, model_id: str = "pocket_preorg") -> str:
    """A registry holding one published, unpromoted version the gate will pass.

    **The test publishes it because the campaign cannot** (EIII.2's `#premise`). The train
    block reports a checkpoint path and never builds a `ModelManifest`; the manifests the gate
    reads come from `ROME/examples/impress/small_molecule_binding/run_asd_surrogates_rome.py`,
    a different program. So this stands in for that trainer -- and nothing here stands in for
    the gate or the registry, both of which are the real ones.

    The numbers are the ones `DEFAULT_BARS` passes: 12 held-out points over 5 groups clears
    `min_holdout_n` 8 and `min_holdout_groups` 4, a calibration of 1.0 sits inside (0.1, 5.0),
    and `logo_r2` 0.42 is positive. `featuriser` and `trained_on` are Model B's own, because
    the gate refuses a stand-in featuriser and a substitute target before it looks at accuracy.
    """
    root = tmp_path / "registry"
    _publish_promotable(root, model_id)
    return str(root)


def test_the_campaign_dispatches_the_seam_and_promotes_through_the_registry(tmp_path):
    """EIII.1's `..._and_still_promotes`, re-pointed by EIII.2 at what promoting now means.

    ~~`ctrl.promotions == 1` once meant a sticky message had carried a checkpoint path.~~
    Struck 2026-12-02: it now means `asteer.registry` moved `models/pocket_preorg/promoted`
    from a `PromotionDecision` whose id the promoted manifest records. The assertion reads
    the same and the claim underneath it is a different and much stronger one, which is why
    the test's name changed with it.
    """
    from asteer.registry import ModelRegistry

    # `goal_promotions=2` against ONE promotable version, bounded by `cpu_hours`: the
    # campaign promotes once and then goes on designing and labelling until its budget is
    # gone. At `goal_promotions=1` the first judgement reaches the goal on cycle 1 and the
    # campaign ends before any design completes -- true, and it would leave this test unable
    # to say that designs and labels ran at all.
    root = _promotable_registry(tmp_path, model_id=SERVED_B)
    ctrl = SteeringController(_policy(registry_root=root, model_id=SERVED_B,
                                      goal_promotions=2))
    outcome, seen = _campaign(tmp_path, ctrl, spending=3.0)
    assert ctrl.async_cycles > 0, "the campaign never reached decide_async"
    assert ctrl.promotions == 1, outcome.summary
    assert outcome.summary["async_cycles"] == ctrl.async_cycles
    # ~~a trial design ran~~ -- struck 2026-12-02 (backlog 127): there is no trial, so every
    # design is a collect design and the promotion rests on the manifest alone.
    assert seen and {d["tag"] for d in seen} == {"collect"}

    registry = ModelRegistry(root)
    promoted = registry.promoted(SERVED_B)
    assert promoted is not None and promoted.version == 1, "the pointer did not move"
    manifest = registry.read_manifest(SERVED_B, 1)
    assert manifest.promoted is True
    assert manifest.promoting_decision_id, (
        "a promoted manifest has to name the decision that promoted it (CON-6)"
    )
    # NOT `[-1]`: the promotion is followed by one `already_promoted` record, because the
    # handler re-judges when the registry state changes and the state after a promotion is a
    # new one. Recorded once and not once per cycle, which is what `_registry_state` is for.
    records = outcome.summary["promotion_decisions"]
    promoted_records = [r for r in records if r["outcome"] == "promote"]
    assert len(promoted_records) == 1, records
    assert promoted_records[0]["decision_id"] == manifest.promoting_decision_id
    # **`no_published_version` for the OTHER served id is the correct second record** (S1b).
    # Model B publishes one version per property now, and this fixture primes only one of
    # them, so the controller judging both must say of the unprimed one exactly what it said
    # of the whole model before job `25392451`'s fix -- that nothing is published under it.
    # Asserting the id makes the difference legible: that refusal is about `ligand_rmsf`, not
    # about the version this test promoted.
    other = [i for i in _promotable_ids("pocket_preorg") if i != SERVED_B]
    rest = [r for r in records if r["outcome"] != "promote"]
    assert [r["rule"] for r in rest] == ["no_published_version", "already_promoted"], rest
    assert rest[0].get("model_id") == other[0], rest[0]


def test_without_a_registry_the_seam_promotes_nothing_and_says_why(tmp_path):
    """An unconfigured handler is not a failure and not a crash.

    `run_campaign.build_spec` refuses this at load since backlog 127, so reaching it means a
    hand-built policy -- and then the campaign designs and labels, the handler records
    `handler_not_configured`, and `rejected_candidates` does not move, because a version
    nobody could judge is not a trainer producing bad models (CON-13).

    **Bounded by its budget and not by a phase.** With the training round gone there is no
    launch cap left to exhaust: `goal_promotions` is the only internal end, and a campaign
    that cannot promote never reaches it. So what stops this one is `cpu_hours`, which is what
    stops the real one too -- the allocation. That is the honest end for a campaign whose
    other job is producing labels, and it is why the spending here is small.
    """
    ctrl = SteeringController(_policy())
    outcome, _seen = _campaign(tmp_path, ctrl, spending=2.0)
    assert ctrl.async_cycles > 0
    assert ctrl.promotions == 0
    assert ctrl.rejected == 0, "insufficient evidence is not counted against the trainer"
    assert outcome.exit_reason != "controller_failed"
    assert set(outcome.summary["promotion_outcomes"]) == {"insufficient_evidence"}
    assert all(r["rule"] == "handler_not_configured"
               for r in outcome.summary["promotion_decisions"])


def test_a_raising_observe_costs_the_four_keys_and_not_the_campaign(tmp_path):
    """Three cycles of `observe()` raising, then it works.  AuCaM uses the base observe
    for those cycles (`campaign.py:2505-2520`) and the phase machine goes on deciding."""

    class _BreaksEarly(SteeringController):
        calls = 0
        base_used = 0

        publish_at = 0
        root = ""

        def observe(self, **kwargs):
            type(self).calls += 1
            if type(self).calls <= 3:
                raise ImportError("asteer is not installed in this checkout")
            if type(self).calls == type(self).publish_at:
                _publish_promotable(Path(type(self).root), SERVED_B)
            return super().observe(**kwargs)

    # THE VERSION APPEARS ON THE FOURTH CALL, so the promotion cannot happen before
    # `observe` has started working: with the training round gone the goal is reached by the
    # first successful judgement, and a registry primed up front would end the campaign on
    # cycle 1 with one `observe` call -- which is not what this test is about.
    root = str(tmp_path / "registry")
    _BreaksEarly.publish_at = 4
    _BreaksEarly.root = root
    ctrl = _BreaksEarly(_policy(registry_root=root, model_id=SERVED_B))
    outcome, _ = _campaign(tmp_path, ctrl)
    assert _BreaksEarly.calls > 3
    assert ctrl.promotions == 1
    assert outcome.exit_reason != "controller_failed"


def test_five_raising_cycles_in_a_row_do_end_it(tmp_path):
    """`max_consecutive_errors` (default 5) — the other side of the same guard."""

    class _AlwaysBreaks(SteeringController):
        def observe(self, **kwargs):
            raise ImportError("asteer is not installed in this checkout")

    outcome, _ = _campaign(tmp_path, _AlwaysBreaks(_policy()))
    assert outcome.exit_reason == "controller_failed"


def test_the_fk_import_is_what_a_missing_asteer_breaks(monkeypatch):
    """The import is function-local, as `acquisition.py` imports `asteer.grouping`, so a
    checkout without `asteer` fails in `observe()` and nowhere earlier."""
    monkeypatch.setitem(sys.modules, "asteer.fk", None)
    ctrl = _primed(SteeringController)
    with pytest.raises(ImportError):
        _observed(ctrl)
    # And the fallback AuCaM reaches for still answers.
    base = CampaignController.observe(
        ctrl,
        queue_snapshot=SimpleNamespace(by_type={}),
        budget={},
        running={},
    )
    assert "queue_snapshot" in base
    assert "lineage_ess" not in base


# ── The shipped campaign ──────────────────────────────────────────────────────


#: The stages and objectives `asd-labels-md.yaml` declares, inline so this stays hermetic
#: (the same shape `test_asd_campaign.py` uses, and for the same reason).
LABEL_SPEC = """
campaign_id: labels-md-under-the-seam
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


def test_the_shipped_campaign_builds_the_seam(tmp_path):
    """`build_spec` is where production picks a controller, so this is where the switch
    from `AsdController` is pinned.  It decides the same things: the equality above is what
    makes changing the production controller a no-op change."""
    import argparse
    import importlib.util

    pytest.importorskip("impress_a")
    label_spec = tmp_path / "labels-md.yaml"
    label_spec.write_text(LABEL_SPEC)

    spec = importlib.util.spec_from_file_location("asd_run_campaign", ASD / "run_campaign.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cfg = {
        "label_input_param": "",
        "score_key": "progress",
        "policy": {"design_in_flight": 2},
        "promotion": {"model_id": "pocket_preorg"},
        "spending": {"cpu_hours": 1.0},
        "capacity": {"cpus": 2},
    }
    args = argparse.Namespace(
        name="asd-seam",
        design_spec=str(tmp_path / "design.yaml"),
        label_spec=str(label_spec),
        run_root=str(tmp_path / "runs"),
        corpus=str(tmp_path / "corpus"),
        checkpoints=str(tmp_path / "ckpt"),
        checkpoint_dir=None,
        label_store=str(tmp_path / "labels"),
        # One surrogate, so the spec declares three workflows rather than five: this test is
        # about the seam being built, and `SurrogateService` is covered on its own.
        surrogates="pocket_preorg",
        model="D",
        no_guard=True,
    )
    built = mod.build_spec(cfg, args)
    assert isinstance(built.controller, SteeringController)
    assert isinstance(built.controller, AsdController)


def test_the_controller_judges_the_ids_that_actually_have_manifests():
    """**The defect job `25392451` found: two versions sat unjudged for a whole hour** (S1b).

    `_promotable` returned the TRAINING unit, `surrogates.models`, which since R2b names a
    model that publishes nothing under its own id. The leg logged
    `insufficient_evidence (no_published_version)` for `pocket_preorg` -- correctly, there was
    no such version -- and never asked about `pocket_preorg.preorg_rmsd` or
    `pocket_preorg.ligand_rmsf`, which is where the manifests were.

    A promotion decision is made against a manifest, so the ids iterated here have to be the
    ids manifests are written under.
    """
    from asteer.promotion import promotable_ids

    ctrl = SteeringController(
        AsdPolicy(model_id="pocket_preorg", surrogates=("pocket_preorg",)))
    got = ctrl._promotable()

    assert set(got) == set(promotable_ids("pocket_preorg"))
    assert "pocket_preorg" not in got, (
        "the trained id publishes no manifest since R2b; judging it is what wasted job 25392451"
    )


def test_a_model_that_was_never_split_still_judges_itself():
    """Models A and C are untouched: an unsplit id expands to itself, not to nothing."""
    ctrl = SteeringController(
        AsdPolicy(model_id="aff_delta", surrogates=("aff_delta", "lig_anchor")))
    assert ctrl._promotable() == ("aff_delta", "lig_anchor")
