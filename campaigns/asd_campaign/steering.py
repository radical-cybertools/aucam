"""SteeringController — the outer loop's seam, which awaits and decides nothing new.

`AsdController` is a ~~four-phase~~ **one-phase** machine driven by `decide(obs)`, a
synchronous call (backlog 127 took the training round and the trial out of it).
Everything the outer loop still owes the project needs to *await* something first: a
promotion gate that asks a model (EIII.2, landed), an FK resampling step that scores lineages
against the promoted surrogate (EIII.3), an acquisition dispatcher that replaces the
scripted one (EIII.4).  AuCaM already has the hook for that — `decide_async`
(`src/aucam/controller.py:274`, dispatched at `src/aucam/campaign.py:2545`) — so this is a
subclass over a working machine rather than a new controller.

**EIII.1's whole content was that the seam decides nothing.**  `decide_async` awaits
`advise()`, records what it said, and then returns `self.decide(obs)` — the inherited phase
machine, unchanged.  `advise()` returns None, and a test asserts the equality rather than an
absence: for the same observation and the same state, this controller's decisions equal
`AsdController`'s.

**EIII.2 added the one thing it does decide: whether to promote.**  Not by overriding `decide`
— that would make the equality above untestable rather than false — but by filling the
`judge_promotion` hook the phase machine calls, which the base leaves empty. So the seam still
launches what the phase machine launches, and it is the only class that moves a registry
pointer.

**Why the await is bounded here and not by `decide_timeout_s`.**  AuCaM's backstop works,
but read what it falls back TO: `_decide` calls `CampaignController.decide(ctrl, obs)` —
the *base* rules — and `AsdController` ships no `LaunchRule` on purpose, because every
launch here is a decision with a reason.  So the fallback launches nothing, and on a
timeout the task is parked in `self._slow_decide` and **every later cycle falls back too,
until it returns** (`campaign.py:2536-2541`).  A reasoner that hangs would therefore stall
the phase machine for the rest of the allocation while the designs already in flight go on
spending.  A bound inside `decide_async` instead returns a degraded answer within the
cycle: the reasoner is abandoned, the phase machine still runs.  `decide_timeout_s` stays
the backstop it is.

**What `observe()` adds, and where each quantity really comes from.**  Four, named once
here because a key in `obs` is a declarable `Goal.metric` — but only if it is a top-level
scalar, since `_check_goals` does `obs.get(goal.metric)` and compares with `<=`/`>=`
(`campaign.py:2983`).  So each is flat, with its detail dict beside it:

    front_size, front_satisfying   the digest's VIEW of the Pareto front, summed over live
                                   design workflows.  Not the front: `CampaignObservation
                                   .digest()` drops `pareto_front` deliberately, so the
                                   nodes never cross the process boundary.
    model_version, labels_written, labelled_designs
                                   what this campaign has promoted and produced, from its own
                                   bookkeeping.  ~~rounds_completed, unconsumed_records~~ went
                                   with the training round (127): this campaign does not
                                   train, and "unconsumed" is three numbers now -- one
                                   `Consumed` set per ROME corpus (CON-7) -- none of which is
                                   the campaign's to report.
    lineage_ess                    `asteer.fk` over the label scores, one lineage per
                                   labelled design.
    label_budget_remaining         what a NEW label could reserve: `limit - projected`,
                                   which nets out the queue as well as what is in flight.

`asteer.fk` is imported function-locally, as `acquisition.py` imports `asteer.grouping`:
nothing here may pull a GPU-wanting package at module scope.  A checkout without `asteer`
makes `observe()` raise `ImportError`, and AuCaM's `_observe` then uses the base `observe()`
for that cycle, warns, and counts it against `max_consecutive_errors` — the four keys
vanish and the campaign survives, which is the right way round.
"""

from __future__ import annotations

import asyncio
import logging
import math
import uuid
from datetime import UTC, datetime
from statistics import mean
from typing import Any

from aucam import PolicyResult, WorkflowMessage

from controller import DESIGN, AsdController

log = logging.getLogger(__name__)


def _fmt(value: float | None) -> str:
    """A number for a log line and a stored reason, or the word for its absence.

    `None` is not `0.0` here: a trial that scored nothing and a trial that scored zero are
    different states, and a reason a reader finds six weeks later has to say which.
    """
    return "none" if value is None else f"{value:.4f}"


def _effect_floor_missing(manifest: Any, bars: Any) -> bool:
    """Whether NEITHER the version nor the campaign declares a floor on improvement.

    The same `max`-of-the-two that `asteer.promotion._effect_floor` computes, asked as a
    question instead: `None` on both sides is the case where the gate's effect-size rule has
    nothing to compare and therefore does not fire.
    """
    return manifest.min_effect_size is None and bars.min_effect_size is None

#: The sticky message that announces a promotion, one name per model.
#:
#: **Per model and not the bare `"model"` the phase machine uses** (EIII.2): AuCaM's stickiness
#: is per `name`, so two models promoted in one campaign under one name would overwrite each
#: other's announcement and the second design to start would see only the later one. This
#: campaign promotes one model, so the distinction costs nothing here and is the shape that
#: survives three. `workflows.apply_model`'s callers read any `model`-prefixed key for it.
MODEL_MESSAGE_PREFIX = "model."


def model_message_name(model_id: str) -> str:
    return f"{MODEL_MESSAGE_PREFIX}{model_id}"


class SteeringController(AsdController):
    """`AsdController` with an awaiting seam, an outer-loop observation, and the gate."""

    def __init__(self, policy: Any = None) -> None:
        super().__init__(policy)
        #: What the last `advise()` said, or why it said nothing.  Diagnostic: recorded,
        #: surfaced in `get_summary()`, and read by no decision in this episode.
        self.reasoning: dict[str, Any] = {"status": "never_called"}
        #: Cycles in which the campaign dispatched `decide_async`.  The seam being
        #: *reached* is a claim about AuCaM's dispatch, so it is counted rather than
        #: assumed.
        self.async_cycles = 0
        #: Per model, the registry state its last judgement was made against, so a cycle that
        #: finds nothing new records nothing. Without it the handler would append one
        #: `no_published_version` per model per policy interval and the decision list would be
        #: a log.
        self._last_judged: dict[str, tuple[Any, ...]] = {}
        #: Every promotion judgement this campaign has made, in order, whether or not it moved
        #: a pointer (EIII.2).
        #:
        #: **The non-promotions are the reason this list exists.** A promotion records itself
        #: durably -- `ModelRegistry.promote` stamps `promoting_decision_id` into the promoted
        #: manifest -- and a decision NOT to promote has nowhere on disk to go, because
        #: `PolicyResult` carries no field for one and R8 gives the checkpoint no cross-job
        #: life. "We held at v3 twice for insufficient evidence" is the sentence that explains
        #: a flat metric curve, so it is kept here and surfaced in `get_summary()`.
        self.promotion_decisions: list[dict[str, Any]] = []

    # ── The seam ──────────────────────────────────────────────────────────────

    async def advise(self, obs: dict) -> dict | None:
        """Ask something that has to be awaited.  Returns None, by design, here.

        EIII.2 (the promotion gate), EIII.3 (FK over lineages) and EIII.4 (acquisition
        dispatch) are the bodies that go here, one episode each.  CON-2's in-allocation
        vLLM backend is the eventual caller and AuCaM's `[llm]` extra is still imported
        nowhere: a seam that arrives with a reasoner attached cannot be reviewed as
        either half.
        """
        return None

    async def decide_async(self, obs: dict) -> PolicyResult:
        """Await the reasoner under our own bound, then decide exactly as before.

        The result of `advise()` is recorded and **not read**.  That is the episode: the
        delegation below is `AsdController.decide`, called with the same observation it
        would have been called with, so every decision this campaign takes is still the
        phase machine's.
        """
        self.async_cycles += 1
        timeout = getattr(self.p, "reason_timeout_s", None)
        try:
            if timeout is None:
                advice = await self.advise(obs)
            else:
                advice = await asyncio.wait_for(self.advise(obs), timeout=float(timeout))
            self.reasoning = {"status": "ok", "advice": advice}
        except TimeoutError:
            # Abandoned inside this cycle, which is the point: outside it, AuCaM would
            # park the call and fall back to rules that launch nothing until it returns.
            self.reasoning = {"status": "timeout", "timeout_s": timeout}
            log.warning(
                "[ASD] advise() exceeded %.3gs — abandoned; the phase machine decides this "
                "cycle",
                float(timeout),
            )
        except Exception as exc:
            self.reasoning = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            log.warning(
                "[ASD] advise() raised %s: %s — the phase machine decides this cycle",
                type(exc).__name__,
                exc,
                exc_info=True,
            )
        return self.decide(obs)

    # ── The promotion handler (EIII.2) ────────────────────────────────────────

    def judge_promotion(self, res: PolicyResult) -> None:
        """Promote through `asteer.registry`, or do not promote. Called every cycle.

        **The gate decides alone, since backlog 127.** EIII.2 combined it with a trial verdict
        -- the mean label score of designs run WITH the candidate -- and the trial is gone:
        `streams.load_promoted` serves the version the pointer names and refuses to serve the
        newest published instead, so an unpromoted candidate cannot reach a design and a trial
        of one cannot exist. ~~The agent may decline a version that passes~~: there is no
        in-vivo evidence to decline it on, and the held-out metrics on the manifest are the
        whole pre-promotion judgement, which is what CON-13 says they are.

        **Every cycle rather than on an event**, because a round runs in another workflow and
        nothing notifies this one. The registry IS the channel. So the judgement is keyed on
        what the registry says, and a state already judged is skipped -- which keeps one record
        per decision instead of one per policy interval.

        **Once per model** (backlog 127 option 3): three surrogates publish, so three can be
        promoted, and D1's hazard is that *"a single sticky value per `(type, name)` would let
        one surrogate's promotion silently overwrite another's"*. Each model is judged against
        its own registry state and announced under its own message name.
        """
        for model_id in self._promotable():
            key = self._registry_state(model_id)
            if key == self._last_judged.get(model_id):
                continue
            self._last_judged[model_id] = key
            self.promotion_decisions.append(self._decide_promotion(res, model_id))

    def _promotable(self) -> tuple[str, ...]:
        """Which models this controller may promote.

        `surrogates` when it is set -- and otherwise the single `model_id`, which is what
        EIII.2 shipped with and what every test that predates three workflows still passes.

        **Each entry is EXPANDED through `promotable_ids`, and that is the whole point of the
        two tables** (S1b; measured by job `25392451`, which judged `pocket_preorg` and nothing
        else). `surrogates` is the TRAINING unit -- one resident workflow per entry, one round
        per entry -- and since R2b Model B trains once and publishes one version per property.
        A promotion decision is made against a MANIFEST, and the manifests live under the
        per-property ids, so iterating the training unit asks the registry about an id nothing
        publishes: the leg logged `insufficient_evidence (no_published_version)` for
        `pocket_preorg` while two per-property versions sat there unjudged.

        **This is why `surrogates` must NOT simply be given the per-property ids instead**: it
        would declare TWO training rounds for a model that trains once. The expansion belongs
        here, where "what may be promoted" is the question, and nowhere else.

        An unsplit model expands to itself, so Models A and C are untouched.
        """
        from asteer.promotion import promotable_ids  # noqa: PLC0415

        declared = (tuple(self.p.surrogates) if getattr(self.p, "surrogates", ())
                    else ((self.p.model_id,) if self.p.model_id else ()))
        out: list[str] = []
        for trained in declared:
            for served in promotable_ids(trained):
                if served not in out:
                    out.append(served)
        return tuple(out)

    def _registry_state(self, model_id: str | None = None) -> tuple[Any, ...]:
        """What the registry says right now about one model, as a comparable key.

        Cheap on purpose -- two directory listings -- because it runs every policy cycle. It
        reads through the same `ModelRegistry` the judgement uses rather than caching, since a
        version published between two cycles is exactly the event this is watching for.
        """
        model_id = model_id or self.p.model_id
        if not self.p.registry_root or not model_id:
            return ("unconfigured",)
        from asteer.registry import ModelRegistry  # noqa: PLC0415

        try:
            registry = ModelRegistry(self.p.registry_root)
            promoted = registry.promoted(model_id)
            return (model_id, tuple(registry.versions(model_id)),
                    None if promoted is None else promoted.version)
        except Exception as exc:  # noqa: BLE001 -- an unreadable registry is judged, not raised
            return ("unreadable", f"{type(exc).__name__}: {exc}")

    def _decide_promotion(self, res: PolicyResult, model_id: str = "") -> dict[str, Any]:
        """One judgement, applied if it promotes and recorded either way.

        Returns the record rather than mutating a log, so a caller can read the outcome it
        just caused. Every return path sets `outcome`, `rule` and `reason`: a judgement with
        no stated reason is one nobody can audit after the allocation is gone.

        `asteer` is imported INSIDE the function, as `_lineage_ess` imports `asteer.fk`: this
        module is imported by `run_campaign` at module scope on every machine, and nothing
        here may pull a package into that graph.
        """
        from asteer.contracts import PromotionDecision, PromotionOutcome  # noqa: PLC0415
        from asteer.promotion import DEFAULT_BARS, PROPERTIES_FOR_MODEL  # noqa: PLC0415
        from asteer.promotion import decide as gate  # noqa: PLC0415
        from asteer.registry import ModelRegistry, RegistryError  # noqa: PLC0415

        insufficient = PromotionOutcome.INSUFFICIENT_EVIDENCE
        # WHAT THIS CAMPAIGN HAD MEASURED WHEN IT JUDGED, recorded beside the gate's reasoning
        # and NOT used by it. `labels_written` and the mean score under the promoted model are
        # the campaign's own state, and a reader asking "why was v3 promoted at that moment"
        # wants to know the corpus was 40 labels deep rather than 4. ~~trial_mean, trial_bar,
        # trial_clears, trial_n~~ -- gone with the trial (backlog 127).
        context = {"labels_written": self.labels_written,
                   "labelled_designs": len(self.scores),
                   "mean_score_under_promoted": mean(self.scores) if self.scores else None,
                   "score_direction": self.p.score_direction}

        def recorded(outcome: Any, rule: str, reason: str, **extra: Any) -> dict[str, Any]:
            rec = {"outcome": getattr(outcome, "value", str(outcome)), "rule": rule,
                   "reason": reason, "model_id": model_id, **context, **extra}
            # INSUFFICIENT_EVIDENCE IS NOT A FAILURE and must not be counted as one (CON-13).
            # `rejected` is what `get_summary` reports as `rejected_candidates` and what a
            # reader would read as "this trainer keeps producing bad models"; a version nobody
            # could judge is not that, and it stays published and unpromoted to be judged
            # again when the corpus is larger.
            if rec["outcome"] != insufficient.value:
                self.rejected += 1
            log.info("[ASD] promotion %s (%s): %s", rec["outcome"], rule, reason)
            return rec

        model_id = model_id or self.p.model_id
        root = self.p.registry_root
        if not root or not model_id:
            # `run_campaign.build_spec` refuses this at load, so reaching it means a
            # hand-built policy. Recorded as unjudgeable rather than raised: the controller's
            # job is to keep deciding, and it cannot judge what it cannot read.
            return recorded(insufficient, "handler_not_configured",
                            "no registry_root or model_id on the policy, so there is no "
                            "registry to read and nothing this controller may promote")
        if model_id not in PROPERTIES_FOR_MODEL:
            return recorded(insufficient, "model_unknown_to_the_gate",
                            f"{model_id!r} is not one of {sorted(PROPERTIES_FOR_MODEL)}")

        registry = ModelRegistry(root)
        versions = registry.versions(model_id)
        if not versions:
            # THE STATE THIS CAMPAIGN IS ACTUALLY IN, and the episode says so in its plan: the
            # train block publishes a checkpoint directory, not a `ModelManifest`, so until a
            # real trainer publishes through `asteer.registry` there is nothing to judge. Not
            # a failure and not a crash -- the campaign keeps collecting.
            return recorded(insufficient, "no_published_version",
                            f"the registry at {root} holds no published version of "
                            f"{model_id}; the campaign's own training round publishes a "
                            "checkpoint path and not a manifest (backlog 127)")

        version = max(versions)
        current = registry.promoted(model_id)
        if current is not None and current.version == version:
            return recorded(insufficient, "already_promoted",
                            f"{model_id} v{version} is already the promoted version",
                            version=version)

        try:
            manifest = registry.read_manifest(model_id, version)
        except (RegistryError, OSError, ValueError) as exc:
            return recorded(insufficient, "manifest_unreadable",
                            f"{model_id} v{version} has no readable manifest: "
                            f"{type(exc).__name__}: {exc}", version=version)

        parent = None
        if manifest.parent_version is not None and manifest.parent_version in versions:
            try:
                parent = registry.read_manifest(model_id, manifest.parent_version)
            except (RegistryError, OSError, ValueError):
                # A missing parent weakens the effect-size rule and is not grounds to refuse:
                # `decide` treats `parent=None` as "no incumbent", which is the truth here.
                parent = None

        judgement = gate(manifest, bars=DEFAULT_BARS, parent=parent)
        ev = {"version": version, "gate_outcome": judgement.outcome.value,
              "gate_rule": judgement.rule, "gate_reason": judgement.reason,
              "evidence": dict(judgement.evidence)}

        if not judgement.promoted:
            return recorded(judgement.outcome, judgement.rule or "gate", judgement.reason, **ev)

        # THE EFFECT FLOOR NOBODY DECLARED, which is EIII.2's criterion 6 moved to the layer
        # that can hold it.
        #
        # The plan says *"the gate reads them and refuses a manifest that omits them"*. J5 does
        # not: `_effect_floor` takes the stricter of the version's declared floor and the
        # campaign's, and `PromotionBars.min_effect_size` is deliberately `None` because "an
        # honest floor is a noise floor, and the noise floor is what J1 and J2 measure". With
        # both sides `None` the effect-size rule DOES NOT FIRE -- so a candidate that improves
        # on its parent by nothing measurable is promoted, and the one number that was supposed
        # to stop it was never compared. All three ROME trainers do declare both on every
        # manifest, so this fires for a hand-built one and for a trainer that stops.
        #
        # Refused HERE and not in the gate: J5's defaulting is deliberate and tested, and how
        # much improvement a campaign demands is the campaign's policy. `INSUFFICIENT_EVIDENCE`
        # and not `HOLD`, because nobody said how big an improvement has to be, so the
        # comparison could not be made -- that is CON-13's middle word exactly.
        #
        # And only once the gate would otherwise promote, because that is the only case where
        # it changes the outcome: reporting it over a refusal the gate already made would bury
        # the real reason, which is J5's own rule-ordering argument one layer up.
        if parent is not None and _effect_floor_missing(manifest, DEFAULT_BARS):
            return recorded(
                insufficient, "effect_floor_undeclared",
                f"{model_id} v{version} would replace v{parent.version} and neither the "
                "manifest nor the campaign declares a `min_effect_size`, so the gate's "
                "effect-size rule never fired and 'better than the incumbent' was not "
                "measured against anything",
                **ev)

        # ~~THE DECLINE~~ -- removed 2026-12-02 by backlog 127. EIII.2 held a version the gate
        # passed when the trial mean did not clear its bar, which was the one judgement its
        # agent could make. The trial is gone and nothing replaced it as pre-promotion
        # in-vivo evidence, because an unpromoted version cannot reach a design at all
        # (`streams.load_promoted`, CON-6). The mean score under the *promoted* model is in
        # `context` above and is deliberately NOT used as a bar: it says how the model being
        # replaced has been doing, so declining a candidate on it would be scoring the
        # incumbent's designs against the challenger.
        decision = PromotionDecision(
            decision_id=uuid.uuid4().hex,
            model_id=model_id,
            to_version=version,
            outcome=PromotionOutcome.PROMOTE,
            decided_at=datetime.now(UTC).isoformat(),
            from_version=current.version if current is not None else None,
            rationale=(f"gate PROMOTE on holdout_n={manifest.holdout_n} over "
                       f"{manifest.n_holdout_groups} group(s), logo_r2={manifest.logo_r2}, "
                       f"calibration={manifest.calibration}; the campaign had written "
                       f"{self.labels_written} label(s) when it judged"),
            evidence={k: float(v) for k, v in judgement.evidence.items()
                      if isinstance(v, (int, float)) and not isinstance(v, bool)},
        )
        try:
            promoted = registry.promote(decision)
        except RegistryError as exc:
            # A refusal is evidence about the candidate, not an error in the loop.
            return recorded(insufficient, "registry_refused", str(exc), **ev)

        # THE PAYLOAD CARRIES NO PATH, which is the other half of CON-6: a consumer resolves
        # `(model_id, version)` through `asteer.registry` and therefore reads the version the
        # pointer names, not one a message asserted. Sticky, so designs already running get it
        # through `reporter.messages()` and every design launched later finds it in
        # `context["messages"]`.
        res.messages.append(WorkflowMessage(
            to=DESIGN,
            name=model_message_name(model_id),
            payload={"model_id": model_id, "version": promoted.version},
            sticky=True,
        ))
        self.current_model = {"model_id": model_id, "version": promoted.version}
        # THE BASELINE AND THE SCORE WINDOW RESET, because both are "under the promoted
        # model" and the promoted model just changed. `baseline` is the mean the outgoing
        # version earned -- kept as the last thing measured rather than cleared, so a flat
        # curve is readable -- and `scores` starts again, because mixing designs from two
        # models into one mean is how a campaign reports an improvement nobody made.
        self.baseline = mean(self.scores) if self.scores else None
        self.scores = []
        self.promotions += 1
        rec = {"outcome": PromotionOutcome.PROMOTE.value, "rule": "", "model_id": model_id,
               "reason": decision.rationale, "decision_id": decision.decision_id,
               "from_version": decision.from_version, **context, **ev}
        log.info("[ASD] PROMOTED %s v%s (decision %s; %d promotion(s))",
                 model_id, promoted.version, decision.decision_id[:8], self.promotions)
        return rec

    # ── The observation ───────────────────────────────────────────────────────

    def observe(self, **kwargs: Any) -> dict:
        """The base observation plus the four outer-loop quantities.

        Each flat key is a number or None.  None rather than a default: `_check_goals`
        treats a missing or None value as unsatisfied, so a goal declared on a quantity
        this campaign cannot measure never fires — and a zero would have claimed a
        measurement instead.
        """
        obs = super().observe(**kwargs)
        front, front_size, front_satisfying = self._front_view(obs)
        lineage = self._lineage_ess()
        obs.update(
            # The front, as the digest lets us see it (not `pareto_front`).
            front=front,
            front_size=front_size,
            front_satisfying=front_satisfying,
            # The trainer.
            surrogate=self._surrogate_view(),
            model_version=(self.current_model or {}).get("version"),
            labels_written=self.labels_written,
            labelled_designs=len(self.scores),
            # The lineages.
            lineage=lineage,
            lineage_ess=lineage["ess"],
            # The budget a new label could reserve.
            label_budget_remaining=self._uncommitted(obs.get("budget") or {}),
        )
        return obs

    def _front_view(self, obs: dict) -> tuple[dict[str, dict], int, int]:
        """Each live DESIGN workflow's view of its own front, and the two sums.

        Design workflows only.  A label run is an IMPRESS campaign too and reports its own
        front, which is a front over LABEL chains — summing the two would add populations
        that are not the same population.
        """
        wf_types: dict[str, str] = obs.get("wf_types") or {}
        per_wf: dict[str, dict] = {}
        for wf_id, report in (obs.get("live_reports") or {}).items():
            if wf_types.get(wf_id) != DESIGN:
                continue
            metrics = dict(getattr(report, "metrics", None) or {})
            if "front_size" not in metrics:
                continue  # a design that has not absorbed a cycle yet
            per_wf[wf_id] = {
                "front_size": int(metrics.get("front_size") or 0),
                "front_satisfying": int(metrics.get("front_satisfying") or 0),
                "target_front": metrics.get("target_front"),
                "best": dict(metrics.get("best") or {}),
                "front_node_ids": list(metrics.get("front_node_ids") or []),
            }
        return (
            per_wf,
            sum(v["front_size"] for v in per_wf.values()),
            sum(v["front_satisfying"] for v in per_wf.values()),
        )

    def _surrogate_view(self) -> dict[str, Any]:
        """The one model this campaign ~~trains~~ **promotes**, as the controller knows it.

        ~~rounds_launched~~ -- gone with the training round (backlog 127). How many rounds have
        run is the resident service's number and this campaign cannot see it; what it can see
        is the registry, which `registry_state` reports.
        """
        return {
            "promoted": self.current_model,
            "baseline_score": self.baseline,
            "registry_state": list(self._registry_state()),
            "rejected_candidates": self.rejected,
            "labels_written": self.labels_written,
            # The last judgement and the tally, so an observation says why the promoted
            # version is what it is (EIII.2). `None` before the first judgement: none has been
            # made, which is not the same as one that promoted nothing.
            "last_promotion_decision": (
                dict(self.promotion_decisions[-1]) if self.promotion_decisions else None),
            "promotion_outcomes": self.promotion_outcomes(),
        }

    def _lineage_ess(self) -> dict[str, Any]:
        """ESS over the labelled lineages, with the score's direction applied.

        One lineage per labelled design, weighted by the FK potential the resampler would
        use: `G = exp(lambda * r)`.  **`r` is not the score.**  `weights()` up-weights
        large `r`, the campaign's score is `induced_fit_risk` and `score_direction` is
        `minimize`, so the reward is `-score`; feeding the score itself would weight the
        WORST lineages heaviest and then report a healthy ESS for a population
        concentrated on exactly the designs the campaign exists to avoid.  Backlog 112 was
        this same sign, one comparison away.

        `collapsed` is None, not False, while the population is smaller than the declared
        threshold: `ess.report` refuses a threshold above `n_particles`, and clamping it
        would silently rewrite a declared number.  A verdict nobody can take yet is not a
        negative verdict.
        """
        from asteer.fk import effective_sample_size, report, weights  # noqa: PLC0415

        out: dict[str, Any] = {
            "n_particles": len(self.scores),
            "threshold": float(getattr(self.p, "ess_threshold", 2.0)),
            "lam": float(getattr(self.p, "fk_lambda", 0.1)),
            "ess": None,
            "fraction": None,
            "collapsed": None,
        }
        if not self.scores:
            return out
        lower_is_better = getattr(self.p, "score_direction", "maximize") == "minimize"
        rewards = [-s for s in self.scores] if lower_is_better else list(self.scores)
        w = weights(rewards, out["lam"])
        out["weights"] = w
        if out["threshold"] <= len(w):
            rep = report(w, out["threshold"])
            out.update(ess=rep.ess, fraction=rep.fraction, collapsed=rep.collapsed)
        else:
            out["ess"] = effective_sample_size(w)
            out["fraction"] = out["ess"] / len(w)
        return out

    def _uncommitted(self, budget: dict) -> float:
        """What a NEW label could reserve in the dimension labels spend.

        `burn[dim]["remaining"]` is `limit - spent - in_flight`, which does not net out the
        launch requests already in the queue; each of those reserves against the same limit
        as soon as a slot frees.  `projected` is `spent + in_flight + queued`, so
        `limit - projected` is the number a decision about launching another label should
        read.  `math.inf` when the campaign limits no such dimension — true, and compared
        correctly by `Goal.satisfied` either way.
        """
        dim = getattr(self.p, "budget_dimension", "gpu_hours")
        entry = (budget.get("burn") or {}).get(dim)
        if not entry:
            return math.inf
        limit = float((budget.get("limits") or {}).get(dim, 0.0))
        projected = entry.get("projected")
        if projected is None:  # no `_budget_view` enrichment (a hand-built observation)
            return float(entry.get("remaining", 0.0))
        return max(0.0, limit - float(projected))

    # ── Reporting ─────────────────────────────────────────────────────────────

    def get_summary(self) -> dict:
        summary = super().get_summary()
        summary.update(
            async_cycles=self.async_cycles,
            reasoning=dict(self.reasoning),
            # EVERY JUDGEMENT, not just the ones that moved a pointer. The promotions are
            # recorded durably by the registry; these are the only record of the holds.
            promotion_decisions=[dict(d) for d in self.promotion_decisions],
            promotion_outcomes=self.promotion_outcomes(),
        )
        return summary

    def promotion_outcomes(self) -> dict[str, int]:
        """How many of each outcome, which is the one-line version of the list above."""
        counts: dict[str, int] = {}
        for rec in self.promotion_decisions:
            key = str(rec.get("outcome") or "?")
            counts[key] = counts.get(key, 0) + 1
        return counts


__all__ = ["SteeringController"]
