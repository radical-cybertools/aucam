"""The three workflow blocks AuCaM launches.

`design` and `label` are each one IMPRESS-A campaign built from its own YAML;
`train` is one ROME fine-tuning round.  All three run on **AuCaM's engine**: it
is passed in as `flow`, which is what CON-1 bought us — ROME submits its round
to the same engine, so the round's tasks are inside AuCaM's block for the train
workflow, cancelled with it and visible to its accounting.

Two things are deliberately NOT `impress_a.integrations.aucam.make_impress_worker`:

* each launch needs its own IMPRESS `campaign_id`, or two designs from the same
  YAML would write into the same run directory;
* the controller needs fields the digest does not carry (which directory a design
  wrote, whether it was a trial, the score a label produced).

Both are small seams the IMPRESS adapter should grow once this shape settles
(`spec_patch=` and `extra_metrics=` on `make_impress_worker`); until then this
module does it here and imports the two adapter helpers it needs, which is why
the private names appear below.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import records  # this directory is on sys.path, as in the other campaigns

log = logging.getLogger(__name__)


# ── IMPRESS-backed blocks ─────────────────────────────────────────────────────


def _impress():
    """IMPRESS's pieces, imported lazily and returned under plain names.

    Lazy because the ROME half of this campaign can run where IMPRESS is not
    installed, and because an import at module scope would make the controller
    untestable without it.
    """
    from impress_a.cli import build_roles, load_spec
    from impress_a.integrations.aucam import (  # private: see the module docstring
        _fit_resources,
        _narrow_budget,
        _ReporterSink,
    )
    from impress_a.compose.interlock import TrustLedger
    from impress_a.integrations.reporting import run_with_sink
    from impress_a.manager import CampaignManager
    from impress_a.tools.registry import Registry

    # **READ, NEVER COPIED.** The interlock's cap fraction is IMPRESS's number; a literal 0.10
    # here would be a second copy that drifts silently and whose drift costs an allocation.
    cap_fraction = float(
        TrustLedger.model_fields["provisional_budget_fraction"].default)

    return SimpleNamespace(
        cap_fraction=cap_fraction,
        build_roles=build_roles,
        load_spec=load_spec,
        sink_cls=_ReporterSink,
        fit_resources=_fit_resources,
        narrow_budget=_narrow_budget,
        run_with_sink=run_with_sink,
        manager_cls=CampaignManager,
        registry_cls=Registry,
    )


class LabelWiringError(ValueError):
    """A label configuration the label spec cannot honour. Raised at LOAD."""


#: The derived property J12 defined, and the name this composite may only be used under.
COMPOSITE = "induced_fit_risk"

#: Its three terms, in ROME's order (`preorg_train_wrapper.SERVED_PROPERTIES`). Declared here
#: rather than imported because `campaign_manager` does not depend on ROME's example package,
#: and repeated rather than inferred because the name means these three and no others.
COMPOSITE_TERMS = ("preorg_rmsd", "rotamer_entropy", "ligand_rmsf")

#: The weights of the combination. **Declared, not fitted**, and empty for equal weighting -
#: the same shape as `Bundle.RISK_WEIGHTS`, so changing them is a diff somebody reads. There is
#: no `induced_fit_risk` ground truth anywhere (decision L2), so a fitted weight would be
#: evidence that is not there.
COMPOSITE_WEIGHTS: dict[str, float] = {}


def composite_score(metrics: dict[str, float], terms: dict[str, dict[str, float]]) -> float:
    """`sigmoid(mean(z))` over the terms, `z = (x - centre) / range`. J12's definition.

    The MEASURED mirror of `Bundle.risk` in ROME, which does this over Model B's predictions
    and is where the definition lives. Same shape, same weights, same bound: all three terms
    are minimised, so a value above its centre is a pocket that reorganises more than the
    centre does, a positive mean z is higher risk, and the sigmoid bounds it into the [0, 1]
    `acquisition.rank` compares against a ceiling. At the declared centres every z is 0 and the
    score is exactly 0.5.

    **The divisor is a declared RANGE and not the measured sigma**, which is a decision taken
    from a measurement: K4 measured `rotamer_entropy` at 0.017 nat with a sigma of 0.018 - a
    spread larger than the value, with one replica of three at exactly 0.000 - so dividing by
    sigma would spend a third of the promotion signal on noise. The ranges are declared in the
    campaign config, where a reader can see them, and each carries what would move it.
    """
    weights = COMPOSITE_WEIGHTS or {t: 1.0 / len(terms) for t in terms}
    z = 0.0
    for term, scale in terms.items():
        span = float(scale["range"])
        z += weights[term] * (float(metrics[term]) - float(scale["centre"])) / span
    return 1.0 / (1.0 + math.exp(-z))


def validate_label_wiring(
    spec_path: str,
    *,
    input_param: str,
    score_key: str,
    spending_limit: dict[str, float] | None = None,
    composite: dict[str, Any] | None = None,
) -> str:
    """Refuse a label wiring the spec cannot honour, and return the score's DIRECTION.

    Every one of these was a silent failure before it was a refusal (backlog 112):

    * `label_input_param: score_designs.input_dir` named a stage that exists nowhere in
      IMPRESS. `spec.params` accepts an entry for any stage, and the composer's validator
      will not catch one that is absent from the graph, so `md_label.design_dir` stayed
      `""` and every label task raised `MissingRootInput`.
    * `score_key: complex_plddt` is a *design*-chain objective. The MD spec reports
      `preorg_rmsd`, `rotamer_entropy` and `ligand_rmsf`, so `digest.best.get` returned
      None, no corpus record was written, `unconsumed` never reached `min_records`, and the
      loop never launched a round - with one `log.warning` per label as the only signal.
    * `spending_limit: {gpu_hours: 0.5}` is below `md_label`'s declared
      `cost: {gpu_hours: 8.1}`, and `_narrow_budget` makes the caller's limit the
      campaign's OWN budget by design, so admission failed `gate="budget"` with
      `transient=True` - **refused this cycle and retried to the wall**.
    * **A limit that clears the declared cost and not the factor of ten.** `Scrutiny` caps a
      pattern this site has not run before at `provisional_budget_fraction` of the budget
      still available (`runtime/executor.py:885-896`), and `_narrow_budget` has just made
      this limit that budget - so a limit merely >= the declared cost is refused at ADMISSION
      with the same `transient=True`, having passed load. Found 2026-12-02 by losing an A100
      allocation to it: job 24877098, `8.100 > 2.000`, forty seconds and exit 0.

    **At load, and not in `_narrow_budget`.** That function is the obvious site for the
    third check and the wrong one: it runs per launch, inside the block, after an
    allocation exists, and a transient refusal there is exactly the failure above. A
    configuration error has to be a load error.

    An empty `input_param` keeps its documented meaning - the smoke's "score your own
    chain" - and skips the first check only.
    """
    imp = _impress()
    spec = imp.load_spec(spec_path)
    stages = list(spec.stages)

    if input_param:
        stage, _, key = input_param.partition(".")
        if stage not in stages:
            raise LabelWiringError(
                f"label_input_param {input_param!r} names stage {stage!r}, which "
                f"{spec_path} does not declare; its stages are {stages}")
        if not key:
            raise LabelWiringError(
                f"label_input_param {input_param!r} has no '<stage>.<key>' key part")

    objectives = {o.name: o for o in spec.objectives}
    direction = "maximize"
    if score_key == COMPOSITE:
        # A risk: higher is worse, by every one of its terms.
        direction = "minimize"
        terms = dict((composite or {}).get("terms") or {})
        if not terms:
            raise LabelWiringError(
                f"score_key {COMPOSITE!r} needs a 'score_composite.terms' block declaring a "
                "centre and a range per term; the composite is not an objective of any label "
                "spec and cannot be read from the digest")
        # Copied from `Bundle.risk`, not paraphrased: the refusal is the reason the name means
        # something. A sigmoid over fewer quantities is a perfectly good number and a different
        # one, and giving it this name is how a metric changes meaning between versions.
        if tuple(sorted(terms)) != tuple(sorted(COMPOSITE_TERMS)):
            raise LabelWiringError(
                f"{COMPOSITE!r} is the judgement over {list(COMPOSITE_TERMS)} and this config "
                f"declares {sorted(terms)}. A sigmoid over fewer quantities is a perfectly good "
                "number and a different one; giving it this name is how a metric changes "
                "meaning between versions")
        for term, scale in terms.items():
            if term not in objectives:
                raise LabelWiringError(
                    f"{COMPOSITE!r} term {term!r} is not an objective of {spec_path}; it "
                    f"declares {sorted(objectives)}")
            if "centre" not in scale or "range" not in scale:
                raise LabelWiringError(
                    f"{COMPOSITE!r} term {term!r} needs both a 'centre' and a 'range'")
            if float(scale["range"]) <= 0:
                raise LabelWiringError(
                    f"{COMPOSITE!r} term {term!r} has range {scale['range']}, which is not a "
                    "divisor; a range is the span a z-score is taken in")
    elif score_key != "progress":
        if score_key not in objectives:
            raise LabelWiringError(
                f"score_key {score_key!r} is not an objective of {spec_path}; it declares "
                f"{sorted(objectives)} (or use 'progress' for the digest's own scalar)")
        # `Direction` is a str enum whose values are "minimize"/"maximize".
        direction = str(getattr(objectives[score_key].direction, "value",
                                objectives[score_key].direction))

    if spending_limit:
        reg = imp.registry_cls().load()
    cap = imp.cap_fraction
    for dim, limit in (spending_limit or {}).items():
        for stage in stages:
            declared = reg.get(stage).cost_model.cost.get(dim)
            if declared is None:
                continue
            if float(limit) < float(declared):
                raise LabelWiringError(
                    f"the label workflow's spending_limit {dim}={limit} is below "
                    f"{stage}'s declared cost {dim}={declared}, so every launch would be "
                    f"refused at the budget gate and retried to the wall")
            if float(limit) < float(declared) / cap:
                raise LabelWiringError(
                    f"the label workflow's spending_limit {dim}={limit} clears {stage}'s "
                    f"declared cost {dim}={declared} but not the interlock: a pattern this "
                    f"site has not run yet is capped at "
                    f"{cap:.0%} of the budget, and _narrow_budget "
                    f"makes this limit the budget, so the cap is "
                    f"{float(limit) * cap:g} and the first launch "
                    f"would be refused at admission and retried to the wall. It needs at "
                    f"least {float(declared) / cap:g}")
    return direction


def _best_composite(
    obs: Any, composite: dict[str, Any]
) -> tuple[float | None, dict[str, float], dict[str, float]]:
    """The best composite over the front, scored PER NODE.

    Never from `digest.best`, which is *"objective name -> the best value on the front, by that
    objective's own direction"* computed per objective INDEPENDENTLY: on a multi-node front its
    three values can come from three different designs, and their composite would describe no
    design at all. One design's triple or nothing.

    A node missing any term is not scored. No node scorable means no score, which is the
    existing rule - a design whose score is unknown must not become a number in the corpus.
    """
    terms = dict(composite.get("terms") or {})
    best: tuple[float, dict[str, float], dict[str, float]] | None = None
    for node in list(obs.pareto_front) or list(obs.feasible):
        values = {t: node.metric(t) for t in terms}
        if any(v is None for v in values.values()):
            continue
        score = composite_score(values, terms)
        if best is None or score < best[0]:   # a risk: lower is better
            zs = {t: (float(values[t]) - float(sc["centre"])) / float(sc["range"])
                  for t, sc in terms.items()}
            best = (score, {t: float(v) for t, v in values.items()}, zs)
    if best is None:
        return None, {}, {}
    return best


def _tagged_sink(base_cls, reporter: Any, extra: dict[str, Any]):
    """The adapter's sink with our own fields on every report it emits.

    On every report rather than only the last one, so the billed keys AuCaM
    charges from (`cpu_hours`, `gpu_hours`, `*_in_use`) are never dropped by a
    final report of our own.
    """

    class _Sink(base_cls):  # type: ignore[misc, valid-type]
        async def report(self, digest) -> None:
            metrics = digest.model_dump(mode="json")
            metrics.update(self._billed(digest))
            metrics.update(extra)
            await self.reporter.emit(score=digest.progress, metrics=metrics, iteration=digest.cycle)
            self.emitted += 1

    return _Sink(reporter)


def is_model_message(name: str) -> bool:
    """Whether a message name announces a model.

    **Two spellings, because stickiness is per name** (EIII.2). The phase machine sends the
    bare `"model"`; `SteeringController` sends `model.<model_id>`, so three models promoted in
    one campaign do not overwrite each other's sticky announcement. A consumer that matched
    only the bare name would silently receive nothing from the controller that passes CON-6,
    which is the quietest way to ship a message.
    """
    return name == "model" or name.startswith("model.")


def promoted_message(messages: dict[str, Any] | None) -> dict[str, Any] | None:
    """The model announcement out of a launch context's sticky messages, if there is one.

    Sorted by name so a context carrying two is resolved the same way twice; a campaign that
    promotes two models into one design is not a thing this controller does, and picking by
    dict order would make the day it happens unreproducible.
    """
    for name in sorted(messages or {}):
        if is_model_message(name) and isinstance(payload := (messages or {})[name], dict):
            return payload
    return None


def apply_model(spec: Any, model: dict[str, Any] | None) -> str | None:
    """Point the design chain at a model.  Returns the version it applied.

    **The one place the real weight swap goes.**  With ROME's `DummyTrainer` there
    is nothing to load, so the prototype records the version and leaves the
    design chain alone — which is enough to prove promotion reaches a design, and
    deliberately not enough to pretend the science changed.  With a real
    LigandMPNN trainer this sets the weights parameter of the sequence-design
    stage and nothing else in the campaign changes.

    **TWO PAYLOAD SHAPES, and the asymmetry is real rather than legacy** (EIII.2).  A *trial*
    candidate arrives as `{"path", "version"}`, because a trial runs designs with a checkpoint
    BEFORE anything is promoted — there is no promoted version to resolve and the path is the
    only handle that exists.  A *promotion* arrives as `{"model_id", "version"}` and carries no
    path, because CON-6 makes the registry pointer the thing that means promoted: this resolves
    the version through `asteer.registry` and so reads what the pointer names rather than what
    a message asserted.

    **A promotion payload carrying a path is refused**, not merged.  A consumer that accepted
    both at once would let a message smuggle weights past the gate, which is what the
    `(model_id, version)` rule exists to stop.
    """
    if not model:
        return None
    version = str(model.get("version", "?"))
    model_id = str(model.get("model_id") or "").strip()
    if not model_id:
        log.info("design: running with trial candidate v%s (%s)", version, model.get("path"))
        # TODO(real trainer): spec.params["ligandmpnn_design"]["<weights key>"] = model["path"]
        return version
    if model.get("path"):
        raise ValueError(
            f"a promotion payload for {model_id} carries a 'path' as well as a version; a "
            "promoted version is resolved through asteer.registry and never handed over as a "
            "filesystem path (CON-6)"
        )
    root = str(model.get("registry_root") or os.environ.get("ASD_REGISTRY_ROOT") or "")
    where = " (no registry root to resolve it against)"
    if root:
        from asteer.registry import ModelRegistry  # noqa: PLC0415

        # Resolved, not trusted: `promoted()` reads the pointer, so this is the version the
        # controller actually promoted rather than the one the message claimed.
        registry = ModelRegistry(root)
        promoted = registry.promoted(model_id)
        if promoted is None or str(promoted.version) != version:
            log.warning(
                "design: the message says %s v%s is promoted and the pointer at %s says %s — "
                "the pointer is the authority",
                model_id, version, root, promoted,
            )
        if promoted is not None:
            version = str(promoted.version)
            where = f" ({registry.version_dir(model_id, promoted.version)})"
    log.info("design: running with promoted %s v%s%s", model_id, version, where)
    return version


def make_design_block(
    spec_path: str,
    run_root: str,
    *,
    model: str = "D",
    guard: bool = True,
    report_interval_s: float = 30.0,
):
    """One IMPRESS-A design campaign per launch, under its own run directory."""

    async def design(reporter: Any, context: dict | None = None, flow: Any = None) -> None:
        imp = _impress()
        ctx = context or {}
        spec = imp.load_spec(spec_path)
        # A directory per launch: two designs from one YAML must not collide.
        spec.campaign_id = f"{spec.campaign_id or 'design'}-{uuid.uuid4().hex[:8]}"
        spec.root = run_root
        design_dir = str(Path(run_root) / spec.campaign_id)

        if narrowed := imp.narrow_budget(spec, ctx.get("spending_limit")):
            log.info("design: caller's limit is now the budget: %s", "; ".join(narrowed))
        imp.fit_resources(spec, ctx.get("resources"))

        # A trial candidate arrives per launch in context["model"]; a promoted one in
        # context["messages"], which AuCaM fills from the sticky value.
        chosen = ctx.get("model") or promoted_message(ctx.get("messages"))
        version = apply_model(spec, chosen)

        extra = {
            "tag": ctx.get("tag", "collect"),
            "design_dir": design_dir,
            "model_version": version,
        }
        mgr = imp.manager_cls(
            spec, imp.build_roles(model, spec, guard), imp.registry_cls().load(), flow=flow
        )
        mgr.executor.cpu_share = int((ctx.get("resources") or {}).get("cpus", 0) or 0) or None
        sink = _tagged_sink(imp.sink_cls, reporter, extra)

        def on_message(manager: Any, name: str, payload: Any) -> None:
            """A model promoted while this design runs."""
            if is_model_message(name):
                extra["model_version"] = apply_model(manager.spec, payload)

        result = await imp.run_with_sink(
            mgr, sink, period_s=report_interval_s, on_message=on_message
        )
        log.info("design %s ended: %s", spec.campaign_id, result.stop_reason)

    return design


def write_label_records(
    store_root: str,
    best: dict[str, Any],
    *,
    design_campaign_id: str,
    node_id: str,
    label_dir: str,
    protocol: str = "",
    source_job_id: str = "",
) -> list[dict[str, Any]]:
    """Every measured quantity in `best` that has a property to supersede, as `LabelRecord`s.

    **This is the link that was missing** (backlog 127). The campaign wrote `records.jsonl`
    and the three ROME trainers read `LabelCorpus(label_root, model_id)`, which wraps
    `asteer.labels.LabelQueue` — so nothing the campaign produced could be trained on, and
    "ROME is the only publisher" would have meant ROME publishing nothing. `grep` for
    `asteer.labels` under `campaign_manager` was zero hits before this.

    **One record per METRIC, not one per label run, and not one for the composite.**
    `asteer.labels_workflow.PROPERTY_FOR_METRIC` is the only place the correspondence between
    what a tool reports and what it supersedes is written: `dg_abfe` -> `dg_corrected`,
    `preorg_rmsd`/`rotamer_entropy`/`ligand_rmsf` each to themselves. So one MD run yields up
    to three records and one ABFE run yields one, which is CON-7's "one `LabelRecord` feeds
    both corpora" at the granularity the corpora actually filter on
    (`LabelRecord.property_name`). The campaign's own composite score is NOT written: it has
    no property to supersede, and a row claiming to be a measurement of `induced_fit_risk`
    would be a row no trainer declares a target for.

    **A metric with no property is skipped, not written under a guessed name.** That is
    `UningestableMetric`'s whole reason for existing, and a zero or a renamed row is how a
    corpus acquires a column nobody can account for.

    **`node_id` is the design WORKFLOW's id, which is the finest identity this path has**, and
    the limitation is worth stating: the label chain runs over one design campaign's whole
    output directory, so the label is about that design run rather than about one node inside
    it. It is the same reason `MeasurementBridge` cannot be used here — it supersedes a
    `Property` on a node of the design tree, and this process holds neither that tree nor the
    plane that owns it. The `__superseded` key the tracker calls half of "done" still wants
    one plane over both.

    `label_id` is `<design workflow>-<metric>`, **deterministic on purpose, and the store is
    what enforces it**: `LabelStore.write` refuses an id it already holds -- *"the store is a
    corpus, so a second copy would weight one measurement twice"*. So a re-labelled design is
    recorded as a duplicate and NOT as a failure: AuCaM retries a transient workflow failure,
    and a retry that raised here would read as a wiring fault in the log for a measurement that
    is already safely in the corpus. ROME's `DataConfig(dedup_key=_label_id)` keys on the same
    field one layer down.
    """
    from asteer.contracts import LabelRecord  # noqa: PLC0415
    from asteer.labels import LabelQueue, LabelStoreError  # noqa: PLC0415
    from asteer.labels_workflow import PROPERTY_FOR_METRIC  # noqa: PLC0415

    queue = LabelQueue(store_root)
    written: list[dict[str, Any]] = []
    for metric in sorted(best):
        mapped = PROPERTY_FOR_METRIC.get(metric)
        if mapped is None:
            continue
        value = best[metric]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        name, kind, unit = mapped
        record = LabelRecord(
            label_id=f"{node_id}-{metric}",
            kind=kind,
            design_campaign_id=design_campaign_id,
            node_id=node_id,
            property_name=name,
            value=float(value),
            produced_at=datetime.now(UTC).isoformat(),
            units=unit,
            protocol=protocol,
            source_job_id=source_job_id or None,
            metadata={"label_dir": label_dir, "reported_as": metric},
        )
        try:
            seq = queue.write(record)
        except LabelStoreError:
            if not queue.store.contains(record.label_id):
                raise
            written.append({"seq": None, "label_id": record.label_id,
                            "property_name": name, "value": record.value,
                            "duplicate": True})
            continue
        written.append({"seq": seq, "label_id": record.label_id,
                        "property_name": name, "value": record.value})
    return written


def make_label_block(
    spec_path: str,
    run_root: str,
    corpus_dir: str,
    *,
    label_store: str = "",
    input_param: str,
    score_key: str,
    composite: dict[str, Any] | None = None,
    model: str = "D",
    guard: bool = True,
    report_interval_s: float = 30.0,
):
    """One IMPRESS-A labelling run over one design's outputs -> one corpus record.

    `score_key` is the objective in the label YAML whose best value is the
    design's score, or the literal `"progress"` for the digest's own scalar.  A
    chain that measured neither produces NO record: a design whose score is
    unknown must not become a 0.0 in the corpus, or a candidate gets promoted on
    the strength of labels that measured nothing.

    `input_param` is `"<stage>.<key>"` in the label YAML's — the one
    place the design's output directory is injected, named in the config rather
    than guessed here.  Empty: nothing is injected, which is only useful for a
    smoke run where the label chain ignores the design's outputs.
    """
    stage, _, key = input_param.partition(".")

    async def label(reporter: Any, context: dict | None = None, flow: Any = None) -> None:
        imp = _impress()
        ctx = context or {}
        design_dir = ctx.get("design_dir")
        if not design_dir:
            raise ValueError("label launched without context['design_dir']")

        spec = imp.load_spec(spec_path)
        spec.campaign_id = f"{spec.campaign_id or 'label'}-{uuid.uuid4().hex[:8]}"
        spec.root = run_root
        if input_param:
            spec.params.setdefault(stage, {})[key] = design_dir
        else:
            log.warning(
                "label: no input_param configured — this run scores its own chain, not %s",
                design_dir,
            )

        imp.narrow_budget(spec, ctx.get("spending_limit"))
        imp.fit_resources(spec, ctx.get("resources"))

        extra: dict[str, Any] = {
            "tag": ctx.get("tag", "collect"),
            "design_wf": ctx.get("design_wf"),
            "design_dir": design_dir,
            "model_version": ctx.get("model_version"),
        }
        mgr = imp.manager_cls(
            spec, imp.build_roles(model, spec, guard), imp.registry_cls().load(), flow=flow
        )
        sink = _tagged_sink(imp.sink_cls, reporter, extra)
        await imp.run_with_sink(mgr, sink, period_s=report_interval_s)

        obs = mgr.observe()
        digest = obs.digest()
        terms: dict[str, float] = {}
        zs: dict[str, float] = {}
        if score_key == COMPOSITE:
            score, terms, zs = _best_composite(obs, composite or {})
        elif score_key == "progress":
            score = digest.progress
        else:
            score = digest.best.get(score_key)
        if score is None:
            log.warning(
                "label: the chain produced no %r (best=%s) — no record written",
                score_key,
                dict(digest.best),
            )
            extra["reason"] = "no_score"
            await sink.report(mgr.observe().digest(status="stopped"))
            return
        record = records.append(
            corpus_dir,
            {
                "id": str(ctx.get("design_wf") or spec.campaign_id),
                "score": float(score),
                # The composite's own inputs, because a score whose terms are not in the
                # corpus cannot be re-derived by a later reader - and the centres and ranges
                # it was taken against are config that may move.
                **({"score_terms": terms, "score_z": zs} if terms else {}),
                "design_dir": design_dir,
                "label_dir": str(Path(run_root) / spec.campaign_id),
                "model_version": ctx.get("model_version"),
                "best": dict(digest.best),
            },
        )
        extra.update({"score": record["score"], "record_id": record["id"]})
        # THE DURABLE HALF, and the only thing a trainer can read (backlog 127). Written
        # AFTER the corpus row and before the final report, so a crash between them leaves a
        # campaign row with no label rather than a label with no campaign row: the first is
        # recoverable by re-labelling and the second would train ROME on a design the
        # campaign has no record of. Failures are logged and do not fail the label: the
        # measurement happened, and losing it to a bad path is a wiring problem the next
        # cycle's log should name rather than an outcome that discards a GPU-hour of MD.
        if label_store:
            try:
                extra["labels"] = write_label_records(
                    label_store,
                    dict(digest.best),
                    design_campaign_id=Path(design_dir).name,
                    node_id=str(ctx.get("design_wf") or spec.campaign_id),
                    label_dir=str(Path(run_root) / spec.campaign_id),
                    protocol=spec_path,
                    source_job_id=os.environ.get("SLURM_JOB_ID", ""),
                )
                log.info("label: wrote %d LabelRecord(s) to %s",
                         len(extra["labels"]), label_store)
            except Exception as exc:  # noqa: BLE001 -- see above
                extra["label_store_error"] = f"{type(exc).__name__}: {exc}"
                log.error("label: could not write LabelRecords to %s: %s", label_store, exc)
        else:
            log.warning(
                "label: no label store configured, so this measurement reaches no trainer -- "
                "the three ROME corpora read an `asteer.labels` queue and `records.jsonl` is "
                "not one (backlog 127)"
            )
        # One more report so the controller sees the score it has to judge.
        await sink.report(mgr.observe().digest(status="stopped"))
        log.info("label: design %s scored %.4f on %s", record["id"], record["score"], score_key)

    return label


# ── ROME ──────────────────────────────────────────────────────────────────────

#: The three models this campaign promotes, and therefore the three surrogate workflows it
#: declares (backlog 127 option 3, D3).
#:
#: **`asteer.promotion.PROPERTIES_FOR_MODEL` is the authority and this is a copy**, because
#: `asteer` may not be imported at this module's scope -- the rule `steering.py` follows for
#: `asteer.fk`. A test asserts the two agree, which is the only thing that keeps a copy honest.
SURROGATE_MODELS = ("lig_anchor", "pocket_preorg", "aff_delta")

#: The message name the controller sends to ask one surrogate for a training round.
TRAIN_MESSAGE = "train"


def surrogate_workflow(model_id: str) -> str:
    """The workflow name for one model: `surrogate_pocket_preorg`, and so on.

    **One rule rather than a table.** The controller addresses a workflow and the promotion gate
    judges a model; a lookup between the two names would be a second place for them to disagree,
    which is the shape of the hazard D1 names about promotion messages one layer along.
    """
    return f"surrogate_{model_id}"


def rome_example_dir(rome_root: str | None = None) -> str:
    """Put ROME's `small_molecule_binding` example on `sys.path` and return the directory.

    **The example is not an importable package**: ROME's `pyproject.toml` has
    `include = ["rome*"]`, so an editable install exposes `rome` and not `examples.impress.*`.
    `asteer/tests/m1/real_substrate.py` solved this first and this copies it -- put the checkout
    root AND the example directory on the path, which is the bare-import branch that
    `run_asd_surrogates_rome.py`'s own try/except already supports.

    `$ASD_ROME_ROOT` wins, then `$WORK_DIR/ROME` (the five checkouts live there on Delta), then
    the sibling of this one. A missing example raises here rather than at `import`, because what
    a reader needs is which directories were looked in.
    """
    candidates = []
    if rome_root:
        candidates.append(Path(rome_root))
    if env := os.environ.get("ASD_ROME_ROOT"):
        candidates.append(Path(env))
    if work := os.environ.get("WORK_DIR"):
        candidates.append(Path(work) / "ROME")
    candidates.append(Path(__file__).resolve().parents[3] / "ROME")
    for root in candidates:
        example = root / "examples" / "impress" / "small_molecule_binding"
        if example.is_dir():
            for entry in (str(root), str(example)):
                if entry not in sys.path:
                    sys.path.insert(0, entry)
            return str(example)
    raise FileNotFoundError(
        "ROME's examples/impress/small_molecule_binding is in none of "
        f"{[str(c) for c in candidates]}; set $ASD_ROME_ROOT or $WORK_DIR. The three surrogate "
        "workflows are ROME's trainers hosted on this campaign's engine (CON-1), so this "
        "campaign cannot run without that checkout."
    )


def make_surrogate_block(
    model_id: str,
    *,
    label_store: str,
    registry_root: str,
    checkpoint_root: str,
    output_dir: str,
    min_samples: int = 20,
    trainer_gpus: int = 1,
    stream_gpus: int = 0,
    poll_interval_s: float = 30.0,
    round_timeout_s: float = 1800.0,
    rome_root: str | None = None,
):
    """One **resident** workflow: this model's `rome.Manager`, its corpus and its stream.

    **Why a workflow and not a service beside the campaign** (backlog 127, option 3). CON-1
    gives AuCaM the only `WorkflowEngine`; ROME's own plan says *"the host owns the body -- here
    the body is AuCam's campaign, and the engine is injected"*; and `build_surrogates` refuses
    `flow=None` because *"three engines over one allocation is three schedulers competing for the
    same nodes with no policy between them"*. **D3 settled the count by measurement** on
    2026-11-19 (jobs `24155998`/`24156746`: three resident streams plus vLLM fit with 28 task
    slots to spare), so ROME's training here is three workflow types and not one with a model
    argument.

    **`auto_train=False`, passed and not defaulted, and that is the reasoner's seam.** Left at
    ROME's default (`rome/trainer.py:181`, `True`) the polling loop fires a round the moment the
    corpus crosses `min_samples` -- which makes *"do the surrogates need updating"* a sample
    count, and that question is the controller's. A round starts when a `train` message arrives
    and nothing else starts one.

    **Messages are polled at the top of each iteration**, which is where `WorkflowReporter
    .messages()` says to call it: *"call it where the workflow can act on them."* Not a
    callback -- a handler runs inside the delivery path and a round is minutes. Two messages
    arriving during one round therefore become one round rather than two, which is the
    behaviour a reasoner asking twice should get.

    **Resident means it does not return.** It pumps, reports, sleeps, and holds its slot until
    AuCaM cancels it at campaign end. `CancelledError` is caught only to let the `finally` stop
    the manager, and is re-raised: a resident workflow that swallowed it would hold its slot
    through shutdown, which is the failure `backend_shutdown_timeout_s` exists for one level up.
    The stop is bounded at 30 s for `_rome_round`'s reason -- *"a teardown that hangs on the way
    out would put the campaign back exactly where the timeout just rescued it from"*.

    **A model with no labels reports idle and does not pretend.** `abfe_label` is unimplemented
    (asteer backlog 132), `dg_abfe` is the only source of `dg_corrected`, and both A and C
    regress on it -- so two of these three will pump 0 every cycle and say so, while their
    streams' `build` raises a named refusal rather than serving a guess.
    """

    async def surrogate(reporter: Any, context: dict | None = None, flow: Any = None) -> None:
        rome_example_dir(rome_root)
        import run_asd_surrogates_rome as asd  # noqa: PLC0415

        settings = asd.Settings(
            output_dir=output_dir,
            label_root=label_store,
            registry_root=registry_root,
            checkpoint_root=checkpoint_root,
            min_samples={model_id: int(min_samples)},
            trainer_gpus={model_id: int(trainer_gpus)},
            stream_gpus=int(stream_gpus),
            poll_interval=float(poll_interval_s),
        )
        s = asd.build_surrogate(flow, settings, model_id, auto_train=False)
        base = {"tag": "surrogate", "model_id": model_id,
                "workflow": surrogate_workflow(model_id)}
        asked = 0

        await s.manager.start()
        try:
            while True:
                for msg in await reporter.messages():
                    if msg.name == TRAIN_MESSAGE:
                        asked += 1
                        log.info("[ASD] %s: the controller asked for a round (%d)",
                                 model_id, asked)
                stats = asd.pump(s)
                timed_out = False
                if asked:
                    asked = 0
                    try:
                        await asyncio.wait_for(
                            s.manager.start_training(force=True), timeout=round_timeout_s)
                    except TimeoutError:
                        # Bounded for `_rome_round`'s reason: in M2 (job 24534359) a round never
                        # completed and the campaign sat on it to the 4-hour wall, spending 16
                        # GPU-hours on about two seconds of work, with nothing logged.
                        timed_out = True
                        log.error("[ASD] %s: a round did not finish within %.0fs",
                                  model_id, round_timeout_s)
                await reporter.emit(score=0.0, metrics={
                    **base,
                    "corpus": int(getattr(s.manager.data, "total_count", 0) or 0),
                    "rounds_completed": int(
                        getattr(s.manager.trainer, "rounds_completed", 0) or 0),
                    "published_version": int(getattr(s.recorder, "version", 0) or 0),
                    "owed": int(stats.get("owed", 0) or 0),
                    "added": int(stats.get("added", 0) or 0),
                    "round_timeout": timed_out,
                })
                await asyncio.sleep(poll_interval_s)
        except asyncio.CancelledError:
            # Caught only so the `finally` runs, then re-raised: AuCaM's cancellation is this
            # workflow's stop signal, and swallowing it holds a slot through shutdown.
            log.info("[ASD] %s: cancelled -- winding the manager down", model_id)
            raise
        finally:
            try:
                await asyncio.wait_for(s.manager.stop(), timeout=30.0)
            except TimeoutError:
                log.error("[ASD] %s: ROME manager did not stop within 30s -- abandoning it",
                          model_id)

    return surrogate




def make_train_block(
    corpus_dir: str,
    checkpoint_dir: str,
    *,
    impl: str = "rome",
    min_records: int = 8,
    train_seconds: float = 5.0,
    gpus: int = 1,
    round_timeout_s: float | None = None,
):
    """One fine-tuning round over the records no round has used yet.

    `impl="rome"` is the real thing: ROME with `auto_train=False`, so a round
    happens only when this block asks for one — the controller decides, never
    ROME.  `impl="fake"` writes the same shape of checkpoint without importing
    ROME, because `import rome` needs Dragon and so cannot run off an
    allocation; it is what the test and a laptop run use.

    `context["target_score"]` is carried through and reported.  It does not gate
    rounds here: ROME's trainer returns a checkpoint path and no quality figure,
    so the bar is measured by the controller's trial.  Once a trainer reports a
    validation metric, this is where "keep training until it clears the target"
    belongs.

    **A round is bounded.**  In M2 (job 24534359) a ROME round never completed:
    the block printed `submitting training round 1` and the campaign sat on it
    until the 4-hour wall, spending 16 GPU-hours on about two seconds of work.
    Nothing failed and nothing logged, so the only symptom was `TIMEOUT`.
    `round_timeout_s` turns that into a reported failure.  It defaults to
    `max(600, 20 * train_seconds)` — derived rather than picked: twenty times
    the work the trainer declares, floored at ten minutes so that Dragon
    placement on a busy node is never what trips it.

    **It is not a complete guard, and it should not be read as one.**  An
    `asyncio` timeout fires only if the event loop is still turning.  If a round
    blocks the loop itself, nothing here runs — which is why the submit-time
    backend check in `delta_sbatch.sh` exists beside it, and why a spec that
    asks for `dragon` carries `backend_startup_timeout_s` as well.
    """
    if round_timeout_s is None:
        round_timeout_s = max(600.0, 20.0 * train_seconds)

    async def train(reporter: Any, context: dict | None = None, flow: Any = None) -> None:
        ctx = context or {}
        pending = records.unconsumed(corpus_dir)
        target = ctx.get("target_score")
        base = {
            "tag": "train",
            "target_score": target,
            "baseline": ctx.get("baseline"),
            "records": 0,
            "candidate": None,
            "version": None,
        }

        if len(pending) < min_records:
            log.warning("train: %d record(s), need %d — nothing to do", len(pending), min_records)
            await reporter.emit(score=0.0, metrics={**base, "reason": "not_enough_data"})
            return

        await reporter.emit(
            score=0.0, metrics={**base, "records": len(pending), "status": "running"}
        )
        if impl == "rome":
            try:
                path, version = await asyncio.wait_for(
                    _rome_round(
                        pending, checkpoint_dir, flow, min_records, train_seconds, gpus
                    ),
                    timeout=round_timeout_s,
                )
            except TimeoutError:
                # The records are deliberately NOT consumed: the round produced
                # nothing, so the next one should see them again.
                log.error(
                    "train: round did not finish within %.0fs — abandoning it. "
                    "%d record(s) left unconsumed for the next round.",
                    round_timeout_s, len(pending),
                )
                await reporter.emit(
                    score=0.0,
                    metrics={
                        **base,
                        "records": len(pending),
                        "status": "stopped",
                        "reason": "round_timeout",
                        "timeout_s": round_timeout_s,
                    },
                )
                return
        else:
            path, version = _fake_round(pending, checkpoint_dir)

        consumed = [str(r["id"]) for r in pending]
        records.mark_consumed(corpus_dir, consumed)
        log.info("train: round published v%s at %s from %d record(s)", version, path, len(consumed))
        await reporter.emit(
            score=1.0,
            metrics={
                **base,
                "records": len(consumed),
                "candidate": str(path),
                "version": version,
                "status": "stopped",
                # The round's own cost, so AuCaM charges it rather than estimating.
                "gpu_hours": round(gpus * train_seconds / 3600.0, 6),
            },
        )

    return train


async def _rome_round(
    pending: list[dict],
    checkpoint_dir: str,
    flow: Any,
    min_records: int,
    train_seconds: float,
    gpus: int,
):
    """A ROME round on AuCaM's engine.  `rome` imports Dragon, so it is local."""
    import rome
    from rome.dummy import DummyTrainer

    manager = rome.Manager(
        asyncflow=flow,
        data_config=rome.DataConfig(
            min_samples=min_records, score_key="score", consume_on_train=False
        ),
        trainer_config=rome.TrainerConfig(
            trainer=DummyTrainer(train_seconds=train_seconds, gpus=gpus),
            checkpoint_dir=checkpoint_dir,
            # The controller decides when to train.  Left on, ROME would start a
            # round on its own as soon as the corpus crossed min_samples.
            auto_train=False,
        ),
    )
    await manager.start()
    try:
        for rec in pending:
            manager.add_training_data(
                score=rec.get("score"), **{k: v for k, v in rec.items() if k != "score"}
            )
        path = await manager.start_training(force=True)
        return path, manager.model_version
    finally:
        # Bounded for the same reason the round is, and separately: a teardown
        # that hangs on the way out of a timeout would put the campaign back
        # exactly where the timeout just rescued it from.  30s is a teardown,
        # not a round.
        try:
            await asyncio.wait_for(manager.stop(), timeout=30.0)
        except TimeoutError:
            log.error("train: ROME manager did not stop within 30s — abandoning it")


def _fake_round(pending: list[dict], checkpoint_dir: str):
    """What a DummyTrainer round leaves behind, without needing Dragon."""
    root = Path(checkpoint_dir) / "fake"
    root.mkdir(parents=True, exist_ok=True)
    version = 1 + sum(1 for p in root.glob("v*") if p.is_dir())
    out = root / f"v{version}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "checkpoint.json"
    path.write_text(
        json.dumps(
            {
                "version": version,
                "trained_on": [str(r["id"]) for r in pending],
                "mean_score": sum(float(r.get("score", 0.0)) for r in pending) / len(pending),
            },
            indent=2,
        )
    )
    # NOT what a `DummyTrainer` round leaves behind, despite this function's name.
    # `train_complete` is ROME's completion contract for an EXECUTABLE trainer --- one
    # whose `as_command()` returns a shell command, where the wrapper writes the marker
    # last so the manager can detect completion without a future the backend may never
    # resolve (`rome/train/base.py:81-89`). `DummyTrainer` runs as a function task and
    # writes no marker: job 24692415 published v1 with `checkpoint.json` alone. The
    # marker is written here only so a `fake` round is self-evidently finished on disk,
    # and **it must not be used as the criterion for a real round** --- M2's criterion 4
    # was written against it and the fake path was the only thing that could pass it.
    (out / "train_complete").write_text("")
    return path, version
