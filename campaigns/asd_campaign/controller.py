"""AsdController — design, label, and promote what a trainer has published.

**Two workflow types and one phase, since backlog 127 (the user's option 2, 2026-12-02):**

    design  one IMPRESS-A design (one lineage), many launches, N in flight
    label   one IMPRESS-A labelling run over one design's outputs -> one LabelRecord

    collect  keep `design_in_flight` designs running, label each as it finishes, and
             judge whatever the registry has published that is not promoted yet

~~train  one ROME fine-tuning round over the records no round has used yet~~ and with it
~~the `training` and `trial` phases~~ — **struck 2026-12-02.** Three reasons, and the first
is the one that settles it:

* **ROME's round belongs to the resident service, not to a campaign workflow.** The train
  block drove `rome.Manager` with `rome.dummy.DummyTrainer` and published a checkpoint
  directory, not a `ModelManifest` — so the promotion gate EIII.2 wired in had nothing to
  read, and giving the dummy a manifest was ruled out by backlog 117's decision 1.
  `ROME/examples/impress/small_molecule_binding/run_asd_surrogates_rome.py` is the publisher:
  three `rome.Manager`s over one engine, each consuming its own `LabelCorpus` and publishing
  **unpromoted** versions through `asteer.registry`.
* **There can be no pre-promotion trial, by CON-6.** `streams.load_promoted` serves the
  version the pointer names and refuses to serve the newest published instead — *"serving the
  newest would put an unvalidated model's scores into the design tree"*. An unpromoted
  candidate therefore cannot reach a design, so a trial of one cannot exist. The held-out
  evidence on the manifest is the whole pre-promotion judgement, which is what CON-13 says it
  is, and the gate is what reads it.
* **The trial was measuring nothing on the shipped design chain anyway.**
  `delta-small-molecule.yaml` declares no surrogate stage, and `apply_model` is a stub with a
  TODO — so "design with the candidate and score those designs" was, on this path, designing
  without it.

What the controller still does with a model is promote it, and only promote it:
`SteeringController.judge_promotion` reads the registry, consults
`asteer.promotion.decide`, and moves the pointer through a `PromotionDecision` (EIII.2).
A promotion is announced by `WorkflowMessage(to="design", name="model.<model_id>",
sticky=True)` carrying `(model_id, version)` and never a path.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from src.aucam import (
    CampaignController,
    LaunchRequest,
    PolicyResult,
    WorkflowMessage,
    WorkflowResult,
)

log = logging.getLogger(__name__)

#: ~~TRAIN~~ and ~~TRAINING, TRIAL~~ are gone with the round (backlog 127). `COLLECT` survives
#: as the tag every design launch carries, which is what the label record and the corpus row
#: are keyed on -- not as a phase, because there is only one.
DESIGN, LABEL = "design", "label"
COLLECT = "collect"


@dataclass
class AsdPolicy:
    """The knobs; `campaign_configs/campaign.yaml` fills them."""

    #: Designs kept in flight.
    design_in_flight: int = 3
    # ~~min_records, trial_n, target_score, promote_margin, max_train_launches~~ -- REMOVED
    # 2026-12-02 by backlog 127, and removed rather than left at a default that decides
    # nothing. The first three sized a training round and a trial this controller no longer
    # runs; the last two were the trial's bar, and there is no trial to measure. ROME's own
    # `DataConfig.min_samples` is where "enough records to train on" lives now
    # (`run_asd_surrogates_rome.py`, `$ASD_MIN_SAMPLES_{A,B,C}`), which is the program that
    # trains. A config still setting one of these is refused by `AsdPolicy(**...)` with a
    # `TypeError` naming it, which is the point of removing them instead of ignoring them.
    #: Which way is better for the label's score. "minimize" for every objective both
    #: label specs declare (`asd-labels-md.yaml:84-87`, `asd-labels-abfe.yaml:65-67`),
    #: and the reason this field exists: `_judge` compared `got >= bar` unconditionally,
    #: so a candidate whose designs were WORSE pre-organised promoted (backlog 112).
    #: `run_campaign.build_spec` sets it from the label spec's own objective rather than
    #: from this config, because the spec is where the direction is true. The default is
    #: what the code did before, so a campaign that does not set it is unchanged.
    score_direction: str = "maximize"
    #: Which surrogates this campaign brings up, as `asteer.promotion.PROPERTIES_FOR_MODEL`
    #: keys them. One resident workflow each (backlog 127 option 3, D3).
    #:
    #: **All three by default, and two of them will be idle, which is the honest state.**
    #: `abfe_label` is unimplemented ([132](BACKLOG.md)), `dg_abfe` is the only source of
    #: `dg_corrected`, and both A and C regress on it -- so they come up, own their streams,
    #: pump nothing and report it. Narrow this to `("pocket_preorg",)` for a run that should not
    #: pay for two idle slots.
    surrogates: tuple[str, ...] = ("lig_anchor", "pocket_preorg", "aff_delta")
    #: Labels written since a model's last round before the controller asks for another.
    #:
    #: **A count, and NOT a drift measure** -- see `_request_rounds`. 0 disables asking, which
    #: with `auto_train=False` means nothing trains: useful for a run that only exercises
    #: design and labelling, and wrong everywhere else.
    min_labels_per_round: int = 8
    #: The model a design round on this arm cannot finish without, or "" when it needs none
    #: (asteer item 175). `run_campaign.build_spec` sets it from the DESIGN SPEC's own stages
    #: -- the same `preorg_score in spec.stages` test `_await_stream` makes -- because the
    #: spec is where that is true; the control arm declares no such stage and a mock chain has
    #: no stream at all, and neither may be ended for the lack of something it never asks.
    scorer_model: str = ""
    #: Asks whether that model can still be scored against: `SurrogateService.serving`, bound
    #: by `run_campaign`. A callable rather than the service itself, so this module keeps
    #: importing neither `impress_a` nor the service, and a test can pass a lambda.
    scorer_available: Callable[[str], bool] | None = None
    #: How many in-campaign promotions end the campaign, or **`None` for no internal goal at
    #: all**, which is the shipped production value and the user's decision of 2026-12-08
    #: (asteer item 131).
    #:
    #: **Why the default is `None`.** A pre-production run is spent on label volume and cost
    #: models, and `goal_promotions: 1` ends it the moment it succeeds -- `_judge` increments
    #: `promotions` and `decide` reads `is_goal_reached()` on the same cycle, so the first
    #: trained promotion hands the nodes back with the corpus barely started. The campaign is
    #: then bounded by the allocation and by AuCaM's per-workflow spending limits, which is
    #: what ended the arms production run and what item 94 argued for.
    #:
    #: **`None`, and NOT `0`.** `is_goal_reached` is `>=`, so `goal_promotions: 0` reads
    #: *already reached* and terminates on cycle one -- the exact opposite of what it looks
    #: like it says. A knob that means "no end" has to be spelled as the absence of one.
    #:
    #: **This is not the only internal end and removing it does not make it so**: `_scorer_is_gone`
    #: below is item 175's, and it is a different claim -- an arm that has lost the model every
    #: design round ends in has nothing a further launch can do. `campaign_smoke.yaml` keeps
    #: `1` deliberately, so the knob stays exercised by a shipped config.
    goal_promotions: int | None = None

    # -- What the outer loop OBSERVES (EIII.1).  None of these four decides anything:
    #    `SteeringController.observe` reports with them and `decide` never reads them.
    #: The FK potential's lambda, G = exp(lam * r).  CON-8's 1/tau with tau ~ 10, which
    #: `asteer/fk/potential.py` states.  **At this value the collapse signal cannot fire on
    #: this campaign's score**: `induced_fit_risk` is a sigmoid, so it is bounded in (0, 1),
    #: and two lineages a whole unit apart differ in weight by exp(0.1) = 1.105 -- ESS stays
    #: above 0.99*n for every population this campaign can produce.  Recorded rather than
    #: patched: lambda belongs to the resampler (EIII.3), and choosing it against a bounded
    #: score wants the spread of `score` in a real corpus to choose against.
    fk_lambda: float = 0.1
    #: ESS below which a lineage population has degenerated.  **1.5 and not 2.0, which the
    #: test caught before this landed**: `collapsed` is `ess < threshold` STRICTLY
    #: (`asteer/fk/ess.py:55-68`), so a threshold equal to the population size fires for
    #: every population that is not exactly uniform -- two lineages scoring 0.4 and 0.6 give
    #: ESS 1.99980 and would have reported a collapse.  A threshold has to sit strictly
    #: below the smallest population it can be applied to, and two lineages is that
    #: population: 1.5 says one of a pair holds about four fifths of the weight.  The verdict
    #: is deferred, not negative, while fewer lineages than this exist.  **An absolute
    #: threshold against a population that GROWS all campaign is EIII.3's question**, not
    #: this episode's -- `ess.py` chose absolute deliberately, so that one number means the
    #: same thing in both loops.
    ess_threshold: float = 1.5
    #: The spending dimension a label consumes, for `label_budget_remaining`.  The shipped
    #: config limits `gpu_hours`; the laptop tests limit `cpu_hours`.
    budget_dimension: str = "gpu_hours"
    #: How long `advise()` may take before the seam abandons it and lets the phase machine
    #: decide.  Two policy intervals at the shipped `policy_interval_s: 5.0`, so a reasoner
    #: may miss one cycle and cannot miss two.  Bounded HERE rather than by AuCaM's
    #: `decide_timeout_s`, for the reason `steering.py`'s docstring gives: that backstop
    #: falls back to the base rules, and this controller declares none.
    reason_timeout_s: float | None = 10.0

    # -- What the PROMOTION HANDLER needs (EIII.2).  Both empty by default, and the default
    #    is what keeps this phase machine exactly as it was: `AsdController` reads neither,
    #    and `SteeringController._judge` is where they decide anything.
    #: The `asteer.registry` root this campaign promotes within -- the same directory the ROME
    #: trainers publish into (`$ASD_REGISTRY_ROOT`, `run_asd_surrogates_rome.py:181`).
    #:
    #: **A pointer under this root is the only thing that means "promoted"** (CON-6). Empty
    #: means the handler has no registry to read, which `run_campaign.build_spec` refuses at
    #: load rather than leaving for promotion time: a campaign that discovers it cannot promote
    #: after an allocation exists is a campaign that runs to the wall (backlog 112's shape).
    registry_root: str = ""
    #: WHICH model this campaign promotes, as `asteer.promotion.PROPERTIES_FOR_MODEL` keys it
    #: (`lig_anchor` / `pocket_preorg` / `aff_delta`).
    #:
    #: There is no defensible default. The gate refuses a version trained on a property this
    #: model may not be promoted for (`substitute_target`), so a wrong `model_id` does not
    #: promote the wrong model -- it refuses every candidate for a reason that reads like a
    #: data problem. Named in the config, checked against the map at load.
    model_id: str = ""
    #: The `asteer.labels` queue root -- the same directory `make_label_block` writes into
    #: (`$ASD_LABEL_ROOT`). The controller does not read labels for training; it RE-GROUPS
    #: them, once, before it asks for a round. See `_request_rounds`.
    #:
    #: Empty means no re-grouping, logged rather than refused: a campaign with no label store
    #: writes no labels either, so there is nothing to re-group, and refusing here would turn
    #: a configuration this campaign already supports into a crash.
    label_store: str = ""


class AsdController(CampaignController):
    def __init__(self, policy: AsdPolicy | None = None) -> None:
        # No LaunchRule: every launch here is a decision with a reason, so the
        # base rules would only duplicate (and race) the phase machine below.
        super().__init__()
        self.p = policy or AsdPolicy()
        #: The promoted model, and the mean label score it has earned so far.
        self.current_model: dict[str, Any] | None = None
        self.baseline: float | None = None
        self.promotions = 0
        #: Labels this campaign has produced.
        #:
        #: ~~Labelled designs not yet used by a round~~ -- struck 2026-12-02 (backlog 127). It
        #: counted what the train workflow reported consuming, and this campaign no longer
        #: trains: the three ROME corpora keep their own `Consumed` sets per model (CON-7), so
        #: "not yet consumed" is three different numbers now and none of them is the
        #: campaign's to know. What the campaign can state is what it wrote.
        self.labels_written = 0
        self.scores: list[float] = []  # label scores under the current model
        self.rejected = 0
        self._to_label: list[dict[str, Any]] = []  # designs waiting for a label launch
        #: `labels_written` as it stood when each model was last asked for a round. The
        #: difference is what `_request_rounds` compares, so a model that has just trained is
        #: not asked again on the next cycle for the same labels.
        self._rounds_asked_at: dict[str, int] = {}
        #: Said once, at ERROR, when the scorer goes: a campaign ending has one reason and
        #: repeating it every five seconds through shutdown is noise over the thing that
        #: matters.
        self._scorer_gone = False

    # ── What finished ─────────────────────────────────────────────────────────

    def on_complete(self, result: WorkflowResult) -> None:
        super().on_complete(result)
        m = dict(result.final_metrics or {})
        tag = m.get("tag", COLLECT)
        ok = result.returncode == 0

        if result.workflow_type == DESIGN:
            # ONE PENDING LABEL PER DESIGN, not one per launch (backlog 141). A design launch
            # is one IMPRESS-A campaign producing many designs, and `md_label` measures ONE
            # complex directly inside the directory it is handed -- so the launch now reports
            # which of its designs it is asking to have measured (`workflows.select_designs`,
            # top-k over its own Pareto front) and this fans out one label apiece. Before
            # this, the run root was passed through as `design_dir` and every label task
            # raised `ProtocolFailed`.
            selected = [d for d in (m.get("designs") or [])
                        if isinstance(d, dict) and d.get("design_dir")]
            for design in selected:
                self._to_label.append(
                    {
                        "tag": tag,
                        "design_dir": design["design_dir"],
                        "node_id": design.get("node_id"),
                        "scored_structure": design.get("scored_structure"),
                        "measured_structure": design.get("measured_structure"),
                        # The grouping its own launch's scaffold pass gave it (backlog
                        # 143). Carried so the label record is written already grouped;
                        # `select_designs` drops a design that has no sequence, because ONE
                        # ungrouped row makes the whole corpus unsplittable.
                        "sequence": design.get("sequence"),
                        "scaffold": design.get("scaffold"),
                        "design_campaign_id": m.get("design_campaign_id"),
                        "design_wf": result.workflow_id,
                        "model_version": m.get("model_version"),
                    }
                )
            if ok and selected:
                log.info("[ASD] design %s offered %d design(s) to label",
                         result.workflow_id, len(selected))
            else:
                log.warning(
                    "[ASD] design %s produced nothing to label (rc=%s, run=%s)",
                    result.workflow_id,
                    result.returncode,
                    m.get("design_run_dir") or "?",
                )

        elif result.workflow_type == LABEL:
            # The label's own key only: `final_score` is the digest's progress,
            # which a label that measured nothing would still report.
            score = m.get("score")
            scored = ok and isinstance(score, (int, float))
            if scored:
                self.labels_written += 1
                self.scores.append(float(score))
            else:
                log.warning(
                    "[ASD] label %s returned no score (rc=%s)",
                    result.workflow_id,
                    result.returncode,
                )

    # ── What to do next ───────────────────────────────────────────────────────

    def decide(self, obs: dict) -> PolicyResult:
        res = PolicyResult()
        running = obs.get("running") or {}
        queued = obs["queue_snapshot"].by_type if obs.get("queue_snapshot") else {}

        def pending(wf_type: str) -> int:
            return int(running.get(wf_type, 0)) + int(queued.get(wf_type, 0))

        # 1. Label every design that has finished.  Launched here rather than
        #    through a WorkflowDependency because the label needs the design's
        #    own output directory, which only its final report carries.
        for pend in self._to_label:
            res.launch_requests.append(LaunchRequest.make(LABEL, context=pend))
        self._to_label.clear()

        # 2. Keep the design population at its declared size.  One phase, so there is no
        #    state in which designs stop being launched short of the goal.
        for _ in range(max(0, self.p.design_in_flight - pending(DESIGN))):
            res.launch_requests.append(LaunchRequest.make(DESIGN, context={"tag": COLLECT}))

        # 3. Judge whatever a trainer has published and the controller has not promoted.
        #    A HOOK, and the base does nothing in it: `AsdController` designs and labels, and
        #    the promotion is `SteeringController`'s because the gate and the registry are
        #    `asteer`'s and this class may not import it at module scope.  Called every cycle
        #    rather than on an event, because publication happens in another process and this
        #    campaign has no notification channel from it -- the registry is the channel.
        self.judge_promotion(res)

        # 4. Ask whichever surrogates are due for a training round.  **A round happens because
        #    the controller asked** (backlog 127 option 3): every surrogate workflow runs with
        #    `auto_train=False`, so nothing else starts one.
        self._request_rounds(res)

        # Ending: the goal if one is declared, or the loss of the thing every design round
        # ends in.  The launch budget `_spent()` used to count was the training round's and
        # there is no round (backlog 127).  At the shipped `goal_promotions: null` the first
        # disjunct is always False (asteer item 131) and the allocation, AuCaM's spending
        # limits or a lost scorer are what stop this campaign.
        res.terminate = self.is_goal_reached() or self._scorer_is_gone()
        return res

    def _scorer_is_gone(self) -> bool:
        """Whether this arm has lost the model its design rounds end in (asteer item 175).

        **Why ending beats carrying on.** Every design round on the steered arm ends in
        `preorg_score`; with no stream to ask, a launch refuses in `_await_stream`'s 120 s and
        the controller launches another, for as long as the allocation lasts. Job `25094107`
        did exactly that for its last 21 minutes. There is nothing a further launch can
        produce, so the honest end is to stop and say which model went.

        **It asks the service, which is the only thing that knows.** `SurrogateService`
        releases its binding once every replica has ended, so "bound" means "answerable" --
        the resident block left a binding in place over a dead stream and logged it, which is
        how one launch at a time was spent discovering it.

        A campaign with no `scorer_model`, or one given nothing to ask, never ends this way.
        """
        if not self.p.scorer_model or self.p.scorer_available is None:
            return False
        try:
            if self.p.scorer_available(self.p.scorer_model):
                return False
        except Exception as exc:  # noqa: BLE001
            # A check that cannot answer is not evidence that the stream died, and ending a
            # campaign on a broken probe is worse than running one on a stale answer.
            log.debug("[ASD] could not ask whether %s is still served: %s",
                      self.p.scorer_model, exc)
            return False
        if not self._scorer_gone:
            self._scorer_gone = True
            log.error(
                "[ASD] %s is no longer served and every design round on this arm ends in it "
                "-- ending the campaign rather than launching designs that cannot finish "
                "(asteer item 175)", self.p.scorer_model,
            )
        return True

    def _request_rounds(self, res: PolicyResult) -> None:
        """One round launched per surrogate that is due. **Due is a count, deliberately.**

        The rule is labels written since that model's last round, against `min_labels_per_round`
        -- which is what the retired `_rome_round` path had through `min_records`, and it is here
        rather than left to ROME because `auto_train=False` means nobody else will ask.

        **This is not drift, and the difference is the point** ([135](BACKLOG.md)). A count fires
        a round when the corpus GROWS and never when the population MOVES, and the second is the
        case this project exists to handle: §5.2's proxy-reward collapse is *"the population
        drifts into B's blind spots, nothing corrects B, and the loop optimizes the surrogate's
        error."* A real signal is a featurised distance between the live design population and
        the corpus a model was last fitted on -- both sides exist, since `asteer.features.embed`
        is what a corpus row and a request share by construction (J4) -- and what it wants first
        is the spread of that distance over one real campaign, so a threshold is a noise floor
        instead of a guess. Shipping the count and saying so is cheaper than shipping a
        threshold nobody measured.

        **Asking is not promoting.** A round produces a published, unpromoted version; the gate
        above decides whether it serves. So an over-eager rule here costs GPU-hours and cannot
        put an unvalidated model in front of a design (CON-6).
        """
        due = self.p.min_labels_per_round
        if due <= 0:
            return
        asked = [m for m in self.p.surrogates
                 if self.labels_written - self._rounds_asked_at.get(m, 0) >= due]
        if not asked:
            return
        self._regroup_corpus()
        for model_id in asked:
            since = self.labels_written - self._rounds_asked_at.get(model_id, 0)
            self._rounds_asked_at[model_id] = self.labels_written
            # ~~A `train` MESSAGE to a resident workflow~~ -- A LAUNCH, since asteer item 175.
            # There is no resident workflow left to address: serving the model is a service
            # the driver owns for the length of the job, because a resident workflow is
            # charged its resources times its wall and died at thirty minutes. A round IS a
            # unit of work with a cost and an end, which is the thing AuCaM schedules and the
            # only thing a `spending_limit` can describe. The non-stickiness that mattered for
            # the message is structural now: a launch happens once by being made.
            res.launch_requests.append(LaunchRequest.make(
                f"train_{model_id}",
                context={"model_id": model_id, "labels_written": self.labels_written},
            ))
            log.info("[ASD] asked %s for a round (%d label(s) written, %d since its last)",
                     model_id, self.labels_written, since)

    def _regroup_corpus(self) -> None:
        """Re-cluster the WHOLE label corpus from the sequences its rows carry.

        **Once per round-asking pass and not once per model**, because a scaffold cluster is a
        property of the corpus rather than of a model: three models re-grouping the same store
        would do the same work three times and, worse, make "which grouping did model C train
        on" a question about ordering.

        **Why it has to happen at all** (backlog 143). `assign_scaffolds` groups ONE design
        launch's tree, and a cluster id is content-addressed over its own members -- two
        singletons become one component the day a design lands between them. So ids assigned in
        launch 1 are not comparable with ids assigned in launch 2, and a corpus holding one
        molecule under two ids is not refused by `holdout_indices`: it is *split on*, and the
        leakage is invisible in the reported numbers. That is a wrong number rather than a
        missing one, which is the failure class 143 already is.

        This keeps the three-repo contract `scaffolds.py` states -- *"impress-a assigns it,
        ROME splits by it, AuCaM holds out by it"*. impress-a still assigns, ROME still only
        splits; the corpus-level pass lands here because this is what decides when a round
        happens.

        **It never fails a round.** A store that cannot be re-grouped leaves every row exactly
        as it was and the round trains on a grouping that is stale rather than on none.
        """
        if not self.p.label_store:
            log.info("[ASD] no label store configured, so no corpus re-grouping before this "
                     "round -- rows keep the cluster their own launch gave them")
            return
        try:
            from asteer.labels import regroup  # noqa: PLC0415

            pass_ = regroup(self.p.label_store)
        except Exception as exc:  # noqa: BLE001 -- see the docstring
            log.error("[ASD] could not re-group the label corpus at %s: %s -- asking for the "
                      "round anyway, on the grouping already on disk", self.p.label_store, exc)
            return
        log.info("[ASD] re-grouped the corpus: %d record(s), %d sequenced, %d group(s), "
                 "%d usable, %d reassigned, rule %s", pass_.records, pass_.sequenced,
                 pass_.groups, pass_.usable_groups, pass_.reassigned, pass_.rule)
        if not pass_.fully_grouped and pass_.records:
            # The loud one. `holdout_indices` refuses a falsy group, so one ungrouped row makes
            # the WHOLE corpus unsplittable and every other label stops counting.
            log.warning("[ASD] %d of %d record(s) carry no sequence and cannot be grouped "
                        "(%s): the scaffold split will refuse the whole corpus",
                        len(pass_.ungrouped), pass_.records,
                        ", ".join(pass_.ungrouped[:5]))
        elif not pass_.can_validate_a_round:
            log.info("[ASD] the corpus has %d cluster(s) of at least a fold's worth: a round "
                     "can train, and the promotion gate will refuse it for holdout groups",
                     pass_.usable_groups)

    def judge_promotion(self, res: PolicyResult) -> None:
        """Promote what a trainer published, if anything qualifies. The base does nothing.

        Here rather than in `decide` so that `SteeringController` overrides a hook instead of
        the phase machine: EIII.1's pinned equality is that the seam decides what the phase
        machine decides, and a subclass that rewrote `decide` would make that claim untestable
        rather than false.
        """
        return None

    # ~~_trial_verdict / _judge / _spent~~ -- REMOVED 2026-12-02 by backlog 127.
    #
    # `_judge` promoted by appending `WorkflowMessage(to=DESIGN, name="model",
    # payload={"path", "version"})`, which is the thing CON-6 says is not a promotion: no gate
    # was consulted and no registry pointer moved. EIII.2 overrode it in `SteeringController`
    # and 117's decision 1 said to retire it rather than keep it beside the real one, and this
    # is that -- a second promotion rule in the base class is a second answer to "what is
    # promoted", which is exactly the ambiguity CON-6 removes.
    #
    # `_trial_verdict` went with it because there is nothing left to compare. It averaged the
    # label scores of designs run WITH the candidate, and an unpromoted candidate cannot reach
    # a design (`streams.load_promoted`). Its arithmetic -- 112's direction and its margin as a
    # DEMAND rather than a concession -- is not lost: it is what `asteer.promotion`'s
    # effect-size rule asks of a manifest, against the parent, before any GPU is spent.
    #
    # `_spent` counted training launches, and there are none.

    def is_goal_reached(self) -> bool:
        """Whether a declared promotion goal has been met -- `False` when none is declared.

        `None` is *no internal goal*, not *a goal of zero*: `>=` would make zero mean the
        campaign has already finished before its first cycle (asteer item 131).
        """
        goal = self.p.goal_promotions
        if goal is None:
            return False
        return self.promotions >= goal

    def get_summary(self) -> dict:
        # ~~phase, train_launches, unconsumed_records~~ -- gone with the training round
        # (backlog 127). `phase` had one value left; `train_launches` counted a workflow this
        # campaign does not declare; and "unconsumed" is three numbers now, one per ROME
        # corpus, and none of them is the campaign's to report. `labels_written` is what the
        # campaign can state about the corpus: what it put in.
        return {
            "promotions": self.promotions,
            "rejected_candidates": self.rejected,
            "labelled_designs": len(self.scores),
            "labels_written": self.labels_written,
            "baseline_score": self.baseline,
            "current_model": self.current_model,
        }
