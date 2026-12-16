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
import time
import uuid
from collections.abc import Sequence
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
    from impress_a.compose.interlock import TrustLedger
    from impress_a.integrations.aucam import (  # private: see the module docstring
        _fit_resources,
        _narrow_budget,
        _ReporterSink,
    )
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
    structure_param: str = "",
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

    # The same check for the structure key, for the same reason: a stage name that the label
    # spec does not declare is backlog 112, and it is refused at LOAD rather than discovered
    # when a task raises after an allocation already exists.
    if structure_param:
        stage, _, key = structure_param.partition(".")
        if stage not in stages:
            raise LabelWiringError(
                f"label_structure_param {structure_param!r} names stage {stage!r}, which "
                f"{spec_path} does not declare; its stages are {stages}")
        if not key:
            raise LabelWiringError(
                f"label_structure_param {structure_param!r} has no '<stage>.<key>' key part")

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


#: How many of a design launch's designs get labelled, when the campaign names no number.
#: A cap and not a quota -- see `select_designs`.
DEFAULT_TOP_K = 4

#: The two output ports one design node carries, and the two structures a `LabelRecord` is
#: about. **Both are `complex` since 2026-12-07, and that is a decision rather than an
#: accident** (backlog 167): boltz's co-folded complex is the best representative of a design,
#: so it is both what `preorg_score` scores and what `md_label` measures. They stay two names
#: because they answer two different questions and could diverge again; a `LabelRecord` now
#: carries the same path under both, which is true rather than redundant.
#:
#: **`structure` is what this used to read, and the reason it cannot is worth keeping.** The
#: note here claimed the two ports *"do not collide, and that is a property of the tool specs
#: rather than luck"*, because `packmin`, `fastrelax`, `filter_shape` and `preorg_score` all
#: declare `structure` and the last three are passthroughs of the second. **That was false.**
#: `preorg_score` declares no input in the campaign, so `compose/composer.py` wires it from
#: `prior[-1]` by TYPE unification -- `boltz_predict.complex` is a `Complex`, as its
#: `structure` port is -- and it passes that through. `artifacts_for` keeps the last writer, so
#: `structure` holds boltz's file when `preorg_score` ran and fastrelax's when it raised, which
#: it did in five of six jobs. **A port whose meaning depends on which stages survived is not a
#: routing key.** `complex` is written by `boltz_predict` alone.
MEASURED_PORT = "complex"       # boltz's co-folded complex: what `md_label` measures
SCORED_PORT = "complex"         # the same file: what `preorg_score` scored


def _property_string(node: Any, name: str) -> str:
    """One of a node's `Property` values as a string, or `""`.

    Mirrors `impress_a.core.scaffolds._string_property` rather than importing it: that one is
    private, and a `Property` is a value object whose `.value` is the whole contract.
    """
    prop = node.properties.get(name) if getattr(node, "properties", None) else None
    value = getattr(prop, "value", None)
    return value.strip() if isinstance(value, str) else ""


def select_designs(tree: Any, objectives: Any, *, top_k: int) -> list[dict[str, Any]]:
    """The designs of one launch that are worth an MD run, best first.

    **This is the answer to [141](BACKLOG.md), and it is a decision rather than a path fix.**
    A design launch is one IMPRESS-A campaign at `replicas: 4`, `max_cycles: 20` and produces
    many designs under one root; `md_label` measures ONE complex, directly inside the directory
    it is handed (`md.protocol.resolve_complex`, non-recursive on purpose). Somebody has to
    choose which, and until this function nobody did: the design workflow reported its run
    root, the label workflow injected it verbatim, and every label task raised `ProtocolFailed`.

    **Feasible first, non-dominated before dominated, then the primary objective.** Three
    shipped rules in that order, and no fourth invented here:

    1. `pareto.feasible` drops anything violating an objective's declared `min`/`max`. That is
       the campaign's own rejection rule -- `conditioning_applied >= 1` means a design that
       diffused unconditioned, and buying MD for one would be measuring the bug.
    2. `pareto_front` goes first, because a non-dominated design is better than a dominated one
       on evidence rather than on a weighting nobody declared. A weighted sum over
       `n_engaged_atoms`, `conditioning_applied` and `induced_fit_risk` would be choosing
       weights for quantities that are not commensurable.
    3. Within each band, the FIRST declared objective -- the campaign's primary, written first
       on purpose -- tie-broken by node id, so two reads of one run select the same designs.

    **Dominated designs are eligible, and the second rule is why that is not a contradiction.**
    `pareto_front` over a SINGLE objective returns exactly one node, so a front-only rule would
    make `top_k` mean one whenever a campaign declares one objective -- silently, and with the
    corpus growth the cap exists to buy quietly lost. Dominated is not rejected; rule 1 is what
    rejects.

    **`top_k` is a cap, not a quota.** Fewer feasible designs than `top_k` means all of them
    are labelled and the shortfall is logged.

    **A node with no `structure` artifact is skipped by name.** That is a design whose chain
    did not reach `fastrelax`, so there is nothing for `md_label` to open; dropping it silently
    would surface later as a label launch failing for a reason this function already knew.

    **So is a node with no sequence, and that one is not tidiness** (backlog 143).
    `asteer.grouping.holdout_indices` raises `Ungrouped` if **any** row's group is falsy, and
    ROME's `_build_job` keeps an ungrouped row rather than dropping it -- so ONE ungrouped
    record collapses the scaffold split for the entire corpus and every other label stops
    counting. Labelling a design the scaffold pass could not read would therefore spend
    0.602-0.793 GPU-h of MD (measured, job `24877649`) to destroy the value of every label
    already bought. The next candidate takes its place.

    **Selecting nothing is logged, and with the two numbers that tell the causes apart**
    (asteer item 161): how many nodes `tree.live()` returned, and that none of them survived
    `feasible`. Zero live is a status/QC question; zero feasible of N live is an
    objective-bounds question. They send a reader to different files.
    """
    from asteer.grouping import SCAFFOLD_PROPERTY, SEQUENCE_PROPERTY  # noqa: PLC0415
    from impress_a.core.pareto import feasible, pareto_front  # noqa: PLC0415

    objs = list(objectives or [])
    live = list(tree.live())
    candidates = feasible(live, objs)
    if not candidates:
        # **THE EXIT THAT FIRES WHEN A COLD START IS DEADLOCKED, AND IT USED TO LOG NOTHING**
        # (asteer item 161). The summary line at the bottom of this function is unreachable
        # from here, so a launch that selected nothing because nothing was ELIGIBLE read
        # identically to one that selected nothing for any other reason -- which is how four
        # launches of job `25013700` reported `selected 0 design(s) to label` with no reason
        # given, and why the cause took a join against another stream to find.
        #
        # **Both numbers, because they are two different diagnoses and one line cannot be read
        # as the other.** `0 live` is a question about status and QC -- a lineage whose task
        # raised is FAILED and never reaches `live()` (asteer item 163) -- and the place to
        # look is `results.jsonl`'s `status` and `failed_tasks`. `0 feasible of N live` is a
        # question about declared objective bounds, which is item 160's territory, and the
        # place to look is the spec's `min`/`max` against the nodes' own metrics.
        log.info(
            "design: selected 0 design(s) to label -- %d live node(s), 0 of them feasible "
            "against %d declared objective(s). %s",
            len(live), len(objs),
            "No node reached `tree.live()`: look at `status` and `failed_tasks` in "
            "results.jsonl, not at the objective bounds" if not live else
            "Nodes reached `tree.live()` and every one violates a declared bound: look at "
            "the objectives' min/max against the nodes' metrics",
        )
        return []
    front = {n.id for n in pareto_front(candidates, objs)}

    primary = objs[0] if objs else None
    name = str(getattr(primary, "name", "") or "")
    # **`==`, never `str()`.** `Direction` is a `str`-Enum, so `Direction.MAX == "maximize"`
    # is True while `str(Direction.MAX)` is `"Direction.MAX"` -- and a comparison through
    # `str()` is False for every objective, which silently orders a maximised campaign
    # worst-first. Caught by a test and not by a run.
    descending = getattr(primary, "direction", "maximize") == "maximize"

    def key(node: Any) -> tuple:
        value = node.metric(name) if name else None
        # A node missing the primary metric sorts LAST within its band, and keeps its place by
        # id: it may be on the front on the strength of the OTHER objectives, and inventing a
        # value for the one it lacks would rank it on a number nobody measured.
        if value is None:
            return (node.id not in front, 1, 0.0, str(node.id))
        return (node.id not in front, 0,
                -float(value) if descending else float(value), str(node.id))

    ranked = sorted(candidates, key=key)
    chosen: list[dict[str, Any]] = []
    for node in ranked:
        if len(chosen) >= max(0, int(top_k)):
            break
        measured = getattr(node.artifacts.get(MEASURED_PORT), "located", None)
        if not measured:
            log.warning(
                "design: node %s is selectable and carries no %r artifact, so there is "
                "nothing for md_label to open -- not labelled",
                node.id, MEASURED_PORT,
            )
            continue
        sequence = _property_string(node, SEQUENCE_PROPERTY)
        if not sequence:
            log.warning(
                "design: node %s carries no %r, so no label written from it could be "
                "grouped -- and ONE ungrouped row makes the WHOLE corpus unsplittable "
                "(holdout_indices refuses a falsy group). Not labelled",
                node.id, SEQUENCE_PROPERTY,
            )
            continue
        chosen.append({
            # THE DIRECTORY `resolve_complex` HAS WANTED ALL ALONG: the stage directory the
            # complex sits in, and not the campaign run root one or more levels above it.
            "design_dir": str(Path(measured).parent),
            "node_id": str(node.id),
            "measured_structure": str(measured),
            "scored_structure": str(
                getattr(node.artifacts.get(SCORED_PORT), "located", "") or ""),
            # Carried, not re-derived. `assign_scaffolds` read the structure once; a second
            # derivation of "the sequence of this design" would digest to a second cluster id
            # for one molecule, which is the disagreement the single pass exists to prevent.
            "sequence": sequence,
            "scaffold": _property_string(node, SCAFFOLD_PROPERTY),
        })
    if len(chosen) < min(int(top_k), len(ranked)):
        log.info(
            "design: %d design(s) to label out of %d feasible (%d non-dominated), cap %d",
            len(chosen), len(ranked), len(front), top_k,
        )
    return chosen


async def _await_stream(spec: Any, timeout_s: float) -> None:
    """Block until Model B's stream is bound, when this arm is one that asks it.

    Returns at once -- and imports nothing -- for an arm with no `preorg_score` stage: the
    control arm declares none and a mock chain has no ROME at all, and neither may be made to
    wait for something it never consults.

    Raises rather than warning. A launch that proceeds unbound spends its budget to produce
    `StreamUnavailable` three times and a `CampaignAborted` whose message names
    `preorg_score` -- the consumer, not the cause. That is job 24974004, 866 seconds.
    """
    stages = [str(name) for name in (getattr(spec, "stages", None) or [])]
    if PREORG_STAGE not in stages:
        return
    from impress_a.tools import asteer_design_agents as design_client  # noqa: PLC0415

    # **EVERY served id, because `preorg_score` asks for every one of them** (S1b, and the
    # hour job `25392451` spent proving it). This waited on `MODEL_B` -- the TRAINED id -- and
    # since R2b nothing binds under it, so all 29 design launches refused after 120 s and the
    # campaign produced nothing for a whole allocation with both streams healthy and heart-
    # beating the entire time. The same stale question `serving()` was asked; this is the
    # layer the module docstring already said makes it too.
    from asteer.promotion import promotable_ids  # noqa: PLC0415

    wanted = promotable_ids(design_client.MODEL_B)
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    waited = False
    while True:
        missing = []
        for model_id in wanted:
            try:
                design_client.stream_for(model_id)
            except design_client.StreamUnavailable:
                missing.append(model_id)
        if not missing:
            if waited:
                log.info("design: %s stream(s) bound after waiting", ", ".join(wanted))
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"no stream bound for {missing!r} (of {list(wanted)!r}) after "
                f"{float(timeout_s):.0f}s, and this campaign's stages include "
                f"{PREORG_STAGE!r}. The surrogate workflow binds it when its ROME "
                "manager starts; if that workflow is resident and running, read its "
                "stream status in the campaign log (asteer items 148, 149)."
            )
        waited = True
        await asyncio.sleep(1.0)


def make_design_block(
    spec_path: str,
    run_root: str,
    *,
    model: str = "D",
    guard: bool = True,
    top_k: int = DEFAULT_TOP_K,
    report_interval_s: float = 30.0,
    # How long a design launch waits for Model B's stream to be bound before refusing.
    # The surrogate is resident and starts first, so this covers a STARTUP RACE and not
    # an outage: a stream still unbound minutes in is a defect, not a slow boot
    # (asteer item 149).
    stream_wait_s: float = 120.0,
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

        extra: dict[str, Any] = {
            "tag": ctx.get("tag", "collect"),
            # **The RUN ROOT, and it is named as one now.** It used to be reported as
            # `design_dir` and injected verbatim into `md_label.design_dir`, where
            # `resolve_complex` looked for a complex directly inside it and found `work/`,
            # `campaign.log` and `manifest.json` -- backlog 141. It stays in the report as
            # provenance: it is what a reader opens to find the campaign this label came from.
            "design_run_dir": design_dir,
            # This launch's own campaign id. It used to be recovered from the run root's
            # basename, which was the same string by construction; with `design_dir` now
            # naming one design's stage directory it is not, so it is reported rather than
            # re-derived from a path whose meaning has changed.
            "design_campaign_id": spec.campaign_id,
            "model_version": version,
            # Filled in below, AFTER the run: a selection cannot be made from a tree that has
            # not been built yet. Declared here so a launch that dies mid-run still reports the
            # key, as an empty list rather than as a missing one.
            "designs": [],
        }
        # A PRECONDITION, NOT A RETRY (asteer item 149). The surrogate workflow is resident
        # and launches on start, so in practice its stream is bound before any design runs --
        # but nothing GUARANTEES it, and `max_failed_cycles: 3` turns a brief unbound window
        # into `CampaignAborted` naming `preorg_score`, which points at the wrong culprit.
        # That is what job 24974004 reported after 866s. Waiting here converts a race into one
        # refusal that names the model.
        #
        # Only for an arm that actually consults Model B: the control arm declares no
        # `preorg_score` stage and the mock chains have no stream at all, and neither may be
        # made to wait for something it never asks for (item 144's lesson, one layer over).
        await _await_stream(spec, stream_wait_s)

        mgr = imp.manager_cls(
            spec, imp.build_roles(model, spec, guard), imp.registry_cls().load(), flow=flow
        )
        mgr.executor.cpu_share = int((ctx.get("resources") or {}).get("cpus", 0) or 0) or None
        sink = _tagged_sink(imp.sink_cls, reporter, extra)

        def on_message(manager: Any, name: str, payload: Any) -> None:
            """A model promoted while this design runs."""
            if is_model_message(name):
                extra["model_version"] = apply_model(manager.spec, payload)

        # WHICH DESIGNS THIS LAUNCH IS ASKING TO HAVE MEASURED (backlog 141). After the run,
        # because the tree is what the run built; reported through one more `sink.report` for
        # the same reason `make_label_block` does it -- AuCaM takes the LAST report's metrics
        # as `final_metrics`, which is the only channel the controller reads.
        #
        # AND ON BOTH PATHS, WHICH IS asteer ITEM 155 AND IS WHAT UNDEADLOCKS E6. A launch
        # whose run ABORTED has still built designs: `_settle` absorbs each reaped round's
        # lineages into the tree BEFORE `max_failed_cycles` raises, so by the time the
        # exception arrives here the tree holds everything the failed launch produced. Four
        # layers below this one are already built to accept them -- IMPRESS stamps a lineage
        # whose stage never ran `NOT_RUN` + suspect rather than FAIL and keeps it rankable
        # (backlog 108), `feasible` tests only objectives that declare a bound and
        # `induced_fit_risk` declares none (decision L2), a missing metric dominates nothing
        # and is dominated by nothing, and `controller.on_complete` fans out labels from
        # `final_metrics["designs"]` with no return-code gate. The ONLY thing that discarded
        # them was this `await` raising past the selection, so job 24997729 spent 0.98 GPU-h
        # on four launches that each built designs and reported none of them.
        #
        # The failure is STILL RAISED below. The launch did fail and must read `rc=1`; the
        # controller does not need it to succeed, and making it succeed would be a lie about
        # three failed rounds.
        async def select_and_report(status: str) -> None:
            try:
                # THE SCAFFOLD PASS, AND THIS IS ITS FIRST PRODUCTION CALLER (backlog 143).
                # `assign_scaffolds` has existed since J20 and nothing in any of the five
                # checkouts called it, which is why `metadata["scaffold"]` was never written and
                # the promotion gate refused every round at `no_heldout_metrics` without raising.
                # Before `select_designs`, because selection now REQUIRES a sequence.
                #
                # Per launch, over this launch's tree. The ids it assigns are not comparable with
                # another launch's -- a single-linkage component changes as designs are added --
                # which is why the controller re-groups the whole corpus from the sequences before
                # it asks for a round. This pass is what puts the sequence on the record.
                from impress_a.core.scaffolds import assign_scaffolds  # noqa: PLC0415

                pass_ = assign_scaffolds(mgr.executor.tree)
                extra["scaffold_pass"] = {
                    "rule": pass_.rule, "nodes": pass_.nodes, "sequenced": pass_.sequenced,
                    "groups": pass_.groups, "usable_groups": pass_.usable_groups,
                    "reassigned": pass_.reassigned, "unreadable": len(pass_.unreadable),
                }
                # A launch whose designs are one cluster is a fact about E6's reachability and
                # belongs in the log rather than only in a dataclass nobody prints.
                log.info("design: scaffold pass %s: %d/%d sequenced, %d group(s), %d usable, "
                         "%d reassigned, %d unreadable", pass_.rule, pass_.sequenced,
                         pass_.nodes, pass_.groups, pass_.usable_groups, pass_.reassigned,
                         len(pass_.unreadable))
                for node_id, why in sorted(pass_.unreadable.items())[:5]:
                    log.warning("design: node %s has no sequence: %s", node_id, why)

                extra["designs"] = select_designs(
                    mgr.executor.tree, spec.objectives, top_k=top_k)
            except Exception as exc:  # noqa: BLE001
                # A selection that fails must not discard a design campaign that succeeded:
                # the designs are on disk either way and the next cycle can re-read them.
                # Named in the report so it is a finding rather than a launch that quietly
                # labelled nothing.
                extra["select_error"] = f"{type(exc).__name__}: {exc}"
                log.error("design: could not select designs to label: %s", exc)
            log.info("design %s selected %d design(s) to label", spec.campaign_id,
                     len(extra["designs"]))
            await sink.report(mgr.observe().digest(status=status))

        # `Exception`, NOT `BaseException`, and the difference is a cancelled launch.
        # `CampaignAborted` is a `RuntimeError`, so `Exception` covers every way a run ends
        # badly; `BaseException` would also catch `CancelledError` and then `await` a report
        # inside it, turning a clean cancel into a traceback. A cancelled launch cannot
        # report and must not try.
        try:
            result = await imp.run_with_sink(
                mgr, sink, period_s=report_interval_s, on_message=on_message
            )
        except Exception as exc:
            extra["run_error"] = f"{type(exc).__name__}: {exc}"
            log.error("design %s FAILED (%s) -- reporting what it built before it did",
                      spec.campaign_id, type(exc).__name__)
            try:
                await select_and_report("aborted")
            except Exception:  # noqa: BLE001
                # NOTHING HERE MAY REPLACE THE ORIGINAL EXCEPTION. A report that fails while
                # handling a failure would otherwise propagate in its place and name the
                # wrong culprit -- which is how item 148 cost three allocations. Logged with
                # its traceback, then dropped; `raise` below re-raises the real cause.
                log.exception("design %s: could not report after a failed run",
                              spec.campaign_id)
            raise
        log.info("design %s ended: %s", spec.campaign_id, result.stop_reason)
        await select_and_report("stopped")

    return design


#: Where the vector of the structure MD actually measured lands, beside -- never instead of --
#: the one Model B is trained and served on. See `_feature_metadata`.
MEASURED_EMBEDDING_KEY = "measured_structure_embedding"


def _feature_metadata(
    property_name: str,
    scored: str,
    measured: str,
    pocket_selection: str = "",
    cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The feature keys one `LabelRecord` carries, or an empty dict and a reason in the log.

    **This is the answer to [142](BACKLOG.md).** Model B's trainer reads `metadata["embedding"]`
    (`preorg.py:71`), drops any row without one, and `PocketPreorgTrainer.validate` refuses the
    round by name -- *"Training on an empty feature set produces a model that predicts the
    corpus mean and reports a plausible NLL for doing it"*. That refusal is the guard put in
    after job `24414064` published a `logo_r2` of -0.19, so it is right and the fix belongs
    here, on the writing side.

    **The feature is the CO-FOLDED complex, because that is what Model B is asked about.**
    `pocket-geom-1` must mean the same thing in the corpus row and in the serving vector, and B
    has two callers that do not see the same molecule: `preorg_score`, last in the design chain,
    which is handed `boltz_predict`'s co-folded complex; and the FK potential, which sees
    backbone-stage `x-hat-0` about forty-five times a trajectory. **Only the first is live** --
    the FK caller needs the Tier-1 CLI denoiser that does not exist (backlog 134) -- so train
    and serve are made to agree for the caller that exists, which is also what `preorg.py:63`
    means by *"the embedding comes from a co-folding model"*.

    **`fastrelax.pdb` is embedded too, and not for training.** It is the structure the MD
    measured, one stage upstream of the one scored, and how far apart the two vectors sit is a
    number nobody has. It lands under `MEASURED_EMBEDDING_KEY`, which no trainer reads, so the
    gap becomes measurable instead of arguable. One extra call, at label time, after an MD run
    that has just cost 0.6-0.8 GPU-h.

    **The featuriser is chosen per PROPERTY and not per record-writer.** `dg_corrected` rows
    belong to Model C, whose featuriser is `chain-metrics-1` -- ten floats out of a mapping
    this function does not hold. Such a row gets NO embedding rather than a pocket-geometry
    vector wearing Model C's label, which is `embed`'s own width check one layer earlier.
    """
    from asteer.features import (  # noqa: PLC0415 -- CON-4: never at module scope
        EMBEDDING_KEY,
        FEATURISER_KEY,
        FeaturiserRefused,
        MissingFeatureExtra,
        UnknownFeaturiser,
        embedding_metadata,
        featuriser_for_property,
    )

    try:
        entry = featuriser_for_property(property_name)
    except (KeyError, UnknownFeaturiser):
        log.warning("label: %s has no featuriser, so its record carries no vector",
                    property_name)
        return {}

    # One MD run supersedes three properties that share a featuriser, so three records would
    # otherwise re-read and re-featurise the same two files three times.
    seen = cache if cache is not None else {}
    if (hit := seen.get(entry.name)) is not None:
        return dict(hit)

    out: dict[str, Any] = {}
    try:
        out.update(embedding_metadata(
            {"structure": scored, "pocket_selection": pocket_selection}, featuriser=entry))
    except (FeaturiserRefused, MissingFeatureExtra, UnknownFeaturiser, OSError) as exc:
        log.warning("label: no %s vector for %s from %s: %s",
                    getattr(entry, "name", "?"), property_name, scored or "<none>", exc)
        seen[entry.name] = {}   # cached too: three properties must not log one refusal thrice
        return {}

    if measured and measured != scored:
        try:
            out[MEASURED_EMBEDDING_KEY] = embedding_metadata(
                {"structure": measured, "pocket_selection": pocket_selection},
                featuriser=entry,
            )[EMBEDDING_KEY]
        except (FeaturiserRefused, MissingFeatureExtra, UnknownFeaturiser, OSError) as exc:
            # Not fatal and not silent: the row still trains, and the gap is simply unmeasured
            # for it. A raise here would discard a measured label over a diagnostic.
            log.warning("label: no %s vector for the measured structure %s: %s",
                        out.get(FEATURISER_KEY, "?"), measured, exc)
    seen[entry.name] = dict(out)
    return out


#: The durable artifact `md.protocol.Measured.save` writes, one per `md_label` task.
MD_ARTIFACT = "md_label.json"

#: The stage that consults Model B. An arm without it -- the control arm, every mock
#: chain -- never waits for a stream, because it never asks one anything.
PREORG_STAGE = "preorg_score"


def scorer_for(design_spec_path: str) -> str:
    """The model a design round on this arm cannot finish without, or `""` (asteer item 175).

    The same question `_await_stream` asks of the spec it is handed, asked once at build time
    so the controller can end a campaign whose scorer has gone without reading a spec itself.
    **Read from the spec and not from a config flag**: the arm is what decides this, and a
    campaign that answered it from a `policy:` key could be told the opposite of what it runs.

    Refuses nothing and raises nothing on an unreadable spec: `""` means *this arm needs no
    scorer*, which is the safe answer -- it can only cost a campaign the end this would have
    given it, never give one it should not have had.
    """
    try:
        from impress_a.tools import asteer_design_agents as design_client  # noqa: PLC0415

        spec = _impress().load_spec(design_spec_path)
        stages = [str(name) for name in (getattr(spec, "stages", None) or [])]
    except Exception as exc:  # noqa: BLE001
        log.warning("could not read %s to see whether it scores against Model B (%s); this "
                    "campaign will not end itself if the stream goes", design_spec_path, exc)
        return ""
    # `design_client.MODEL_B` and not a literal: the id the gate promotes, the id the stream
    # is bound under and the id this returns have to be one spelling, which is the rule
    # `round_workflow` states for workflow names.
    return str(design_client.MODEL_B) if PREORG_STAGE in stages else ""


def read_label_spreads(label_dir: str) -> dict[str, dict[str, Any]]:
    """The per-metric `sigma` and `n_replicates` a label run measured, off its own artifact.

    **Backlog 145, and the artifact is the carrier because the digest cannot be.**
    `md.ensemble.spread` computes the replicate spread and `md.protocol.as_task_result`
    reports it under a top-level `sigmas` key -- deliberately NOT as a metric, because *"a
    sigma describes a distribution, not a molecule"*, and `labels_workflow.POSTERIOR_ONLY`
    refuses that class of name for the same reason. But only `metrics` become node properties,
    so the sigma reaches no node, no observation and no digest: `digest.best` is one scalar
    per objective, and there is no shape of digest that could carry a sigma without making it
    a metric, which the rule above forbids. `md_label.json` carries `{value, sigma, unit,
    n_replicates, per_replicate, reason}` per metric, durably, and this reads it.

    **`{}` is a normal answer and not a failure.** A mock chain writes no artifact, and a label
    is a target whether or not anyone can put an error bar on it -- the same reason
    `MeasurementBridge.ingest` takes `sigma` as optional.

    **More than one artifact refuses rather than picks.** A launch labels ONE design since
    backlog 141, so two artifacts mean the assumption this reader rests on is false; choosing
    between them would file one design's spread against another's measurement, which is a
    worse row than no sigma because it looks like evidence.
    """
    if not label_dir:
        return {}
    try:
        found = sorted(Path(label_dir).rglob(MD_ARTIFACT))
    except OSError as exc:
        log.warning("label: could not search %s for %s: %s", label_dir, MD_ARTIFACT, exc)
        return {}
    if not found:
        return {}
    if len(found) > 1:
        log.warning(
            "label: %d %s artifacts under %s (%s) -- a launch labels one design since backlog "
            "141, so this is not a shape this reader can read. No sigma is attached, rather "
            "than one design's spread being filed against another's measurement",
            len(found), MD_ARTIFACT, label_dir, ", ".join(str(p) for p in found[:3]),
        )
        return {}
    try:
        payload = json.loads(found[0].read_text())
    except (OSError, ValueError) as exc:
        log.warning("label: could not read %s: %s", found[0], exc)
        return {}
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        log.warning("label: %s carries no `metrics` mapping", found[0])
        return {}
    return {str(name): entry for name, entry in metrics.items()
            if isinstance(entry, dict) and "value" in entry}


def _md_artifact(label_dir: str) -> Path | None:
    """The ONE `md_label.json` under `label_dir`, or None with the reason logged.

    Extracted so the leg length and the sampling are read off the **same** artifact by the
    **same** rules. Two readers with two copies of the discovery is how one of them ends up
    picking an artifact the other refused, and then a record proves half a protocol.

    **More than one artifact refuses rather than picks**, which is `read_label_spreads`' rule.
    """
    if not label_dir:
        return None
    try:
        found = sorted(Path(label_dir).rglob(MD_ARTIFACT))
    except OSError as exc:
        log.warning("label: could not search %s for %s: %s", label_dir, MD_ARTIFACT, exc)
        return None
    if len(found) != 1:
        if found:
            log.warning(
                "label: %d %s artifacts under %s -- refusing to pick one, so the record will "
                "say the protocol is unrecorded rather than guess it",
                len(found), MD_ARTIFACT, label_dir,
            )
        return None
    return found[0]


def read_label_sampling(label_dir: str) -> tuple[float | None, int | None]:
    """`(timestep_fs, frames_per_ns)` off the same artifact, or `(None, None)`.

    **Row 197, 2026-12-10, and it is the leg length's problem one level down.** `ns_per_leg`
    made the leg LENGTH provable; this makes the SAMPLING provable, and the two are
    independent: `analysis.rotamer_entropy` is a plug-in Shannon entropy over three bins, so
    two labels can agree on `apo=1,holo=1:x3` and still not be one corpus because one of them
    put five times as many frames in the label window. Measured on 23 labels already on disk,
    the shift is **+0.0024 nats median** between 50 and 100 window frames, 17 of 23 the same
    sign -- small, but systematic and correlated with WHICH JOB wrote the label.

    **Both `None` or neither.** A record that proves its timestep and not its frame rate would
    produce a partial signature that compares equal to another partial one, which is exactly
    the silent pooling this exists to stop -- so `LabelRecord.protocol_signature` returns
    `None` unless it has all of it, and this returns a pair rather than two separate reads.

    Artifacts written before `md_label.json` carried these fields give `(None, None)`:
    the nearest thing they hold is the free-text note `"hmr"` per replicate, which is not a
    timestep and is not checkable.
    """
    found = _md_artifact(label_dir)
    if found is None:
        return None, None
    try:
        payload = json.loads(found.read_text())
    except (OSError, ValueError) as exc:
        log.warning("label: could not read %s: %s", found, exc)
        return None, None
    raw_dt, raw_f = payload.get("timestep_fs"), payload.get("frames_per_ns")
    if raw_dt is None or raw_f is None:
        log.info(
            "label: %s records timestep_fs=%r frames_per_ns=%r; the record will say the "
            "sampling is unrecorded rather than assume the current default",
            found, raw_dt, raw_f,
        )
        return None, None
    try:
        dt, frames = float(raw_dt), int(raw_f)
    except (TypeError, ValueError):
        log.warning("label: %s has a non-numeric timestep or frame rate; unrecorded", found)
        return None, None
    if dt <= 0 or frames <= 0:
        log.warning(
            "label: %s reports timestep_fs=%r frames_per_ns=%r; a zero or negative reads as a "
            "measured value and there is no such run, so unrecorded", found, raw_dt, raw_f,
        )
        return None, None
    return dt, frames


def read_label_protocol_ns(label_dir: str) -> dict[str, float] | None:
    """The MD leg length per leg, off the same `md_label.json` the spreads come from.

    **Backlog 186 step 4, and `protocol` is why this exists.** `LabelRecord.protocol` holds a
    mutable PATH -- `campaigns/asd-labels-md-shakedown.yaml` -- byte-identical on a 1 ns record
    and a 5 ns one, so a pooled corpus could not prove its own commensurability and this
    project's rule is that a corpus mixing the two is not a corpus. The number was only ever
    beside the run, in `md_label.json`'s `ns_per_leg`, so proving it needed a probe AND a
    surviving run root.

    **`None` means NOT RECORDED and is never silently 1 ns.** A mock chain writes no artifact
    and an older run root may be gone; a record that cannot prove its protocol must say so,
    because the alternative -- defaulting -- is exactly how a 5 ns label would enter a 1 ns
    corpus unnoticed. Same discovery rules as `read_label_spreads`: more than one artifact
    refuses rather than picks.
    """
    found = _md_artifact(label_dir)
    if found is None:
        return None
    try:
        payload = json.loads(found.read_text())
    except (OSError, ValueError) as exc:
        log.warning("label: could not read %s: %s", found, exc)
        return None
    raw = payload.get("ns_per_leg")
    if not isinstance(raw, dict) or not raw:
        log.warning("label: %s carries no `ns_per_leg`; the record will say unrecorded", found)
        return None
    out: dict[str, float] = {}
    for leg, ns in raw.items():
        try:
            val = float(ns)
        except (TypeError, ValueError):
            log.warning("label: %s has a non-numeric ns for leg %r; unrecorded", found, leg)
            return None
        if val <= 0:
            log.warning("label: %s reports ns=%r for leg %r; unrecorded", found, ns, leg)
            return None
        out[str(leg)] = val
    return out


def _spread_for(metric: str, value: float,
                spreads: dict[str, dict[str, Any]]) -> tuple[float | None, int, str]:
    """`(sigma, replicates, reason)` for one metric, or no sigma and why not.

    **The value-match guard is the point of this function.** `best` is `digest.best`, *"the
    best value on the front, by that objective's own direction"*, computed per objective
    INDEPENDENTLY -- `_best_composite` already records that on a multi-node front its values
    can come from different designs. A sigma read from one artifact and attached to a value
    that came from another design would be a WORSE row than no sigma: a number that looks like
    evidence and describes a different molecule. So the spread is attached only when the
    artifact's own value is the value being recorded.
    """
    entry = spreads.get(metric)
    if entry is None:
        return None, 1, (
            f"no {MD_ARTIFACT} reported {metric!r}; a mock chain writes no artifact, and a "
            "label is a target whether or not anyone can put an error bar on it"
        )
    measured = entry.get("value")
    if not isinstance(measured, (int, float)) or isinstance(measured, bool) \
            or not math.isclose(float(measured), float(value), rel_tol=1e-9, abs_tol=1e-12):
        return None, 1, (
            f"{MD_ARTIFACT} reports {metric}={measured!r} and this row records {value!r}; on a "
            "multi-node front `digest.best` takes each objective's best independently, so the "
            "spread may describe a different design and is not attached to this one"
        )
    sigma = entry.get("sigma")
    # `n_replicates` and not `len(per_replicate)`: the artifact counts the replicas that
    # YIELDED a value, and a replica that produced nothing is not one the spread folds.
    replicates = entry.get("n_replicates")
    replicates = int(replicates) if isinstance(replicates, int) and replicates >= 1 else 1
    if not isinstance(sigma, (int, float)) or isinstance(sigma, bool):
        # The artifact's OWN words, which say it better than this module could: at one replica
        # it reads "a spread needs two, and a label with no sigma is what `acquisition.rank`
        # refuses a candidate for". `sigma=None` and never 0.0 -- a zero sigma would claim the
        # measurement had no uncertainty, which no MD measurement ever has.
        return None, replicates, str(entry.get("reason") or
                                     f"{MD_ARTIFACT} reports no sigma for {metric!r}")
    return float(sigma), replicates, ""


def write_label_records(
    store_root: str,
    best: dict[str, Any],
    *,
    design_campaign_id: str,
    node_id: str,
    label_dir: str,
    protocol: str = "",
    source_job_id: str = "",
    scored_structure: str = "",
    measured_structure: str = "",
    pocket_selection: str = "",
    sequence: str = "",
    scaffold: str = "",
    spreads: dict[str, dict[str, Any]] | None = None,
    protocol_ns: dict[str, float] | None = None,
    timestep_fs: float | None = None,
    frames_per_ns: int | None = None,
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

    **`node_id` identifies ONE DESIGN, since backlog 141.** ~~The label chain runs over one
    design campaign's whole output directory, so the label is about that design run rather
    than about one node inside it.~~ That was true and it was the first of E6's four open
    joints: `md_label` measures one complex and was being handed a campaign run root. The
    design workflow now chooses -- `select_designs`, top-k over its own Pareto front -- and the
    label workflow carries that node's id, its stage directory and its two structures here. It
    is still not a `Property` on a node of the design tree, which is why
    `MeasurementBridge` cannot be used — it supersedes a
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

    **`spreads` is `read_label_spreads`'s answer, and that is backlog 145.** One metric's
    `{value, sigma, n_replicates, reason}` off `md_label.json`, attached only when the
    artifact's value IS the value being recorded -- `_spread_for` has the reasoning. Optional,
    mirroring `MeasurementBridge.ingest`'s `sigma=`/`replicates=`: a label is a target whether
    or not anyone can put an error bar on it, and a mock chain writes no artifact.

    **The grouping keys are written here, and that is backlog 143.** `scaffold_split` reads
    `metadata["scaffold"]`; nothing wrote one; so the split came back `([], [])`, the round
    published *"no scaffold-cluster split was possible"*, and `asteer.promotion.decide` refused
    at its FIRST rule -- `no_heldout_metrics` -> `INSUFFICIENT_EVIDENCE` -- **without raising**.
    `sequence` and `scaffold` come from the design node `select_designs` chose, where
    `assign_scaffolds` put them. Assembled through `grouping_metadata` and never by hand, for
    the reason that function's docstring gives: three repos read these keys, and a row with a
    sequence and no cluster must look the same in all three. This mirrors
    `asteer.labels_workflow.MeasurementBridge._grouping`, refusal wording included -- that one
    reads the node over the control plane, this one is handed what the launch already knew.
    """
    from asteer.contracts import LabelRecord  # noqa: PLC0415
    from asteer.grouping import (  # noqa: PLC0415
        SCAFFOLD_PROPERTY,
        SEQUENCE_PROPERTY,
        grouping_metadata,
    )
    from asteer.labels import LabelQueue, LabelStoreError  # noqa: PLC0415
    from asteer.labels_workflow import PROPERTY_FOR_METRIC  # noqa: PLC0415

    sequence, scaffold = (sequence or "").strip(), (scaffold or "").strip()
    if sequence and scaffold:
        grouping = grouping_metadata(sequence, scaffold)
    elif sequence:
        grouping = grouping_metadata(sequence, None, reason=(
            "the node carries a sequence and no scaffold: run the campaign's scaffold pass "
            "(impress_a.core.scaffolds.assign_scaffolds) over the design tree, then this row "
            "can be grouped from the sequence it carries"))
    elif scaffold:
        # Refused rather than copied, exactly as `_grouping` refuses it: a cluster id with no
        # sequence beside it can never be recomputed, and a single-linkage component changes as
        # designs are added. The label is still written -- it cost GPU-hours -- and says why.
        grouping = grouping_metadata(None, None, reason=(
            f"the node carries {SCAFFOLD_PROPERTY!r} but no {SEQUENCE_PROPERTY!r}, so the "
            "cluster could never be recomputed and is not copied onto the label"))
    else:
        grouping = grouping_metadata(None, None, reason=(
            f"the node carries neither {SCAFFOLD_PROPERTY!r} nor {SEQUENCE_PROPERTY!r}, so "
            "this label cannot be grouped now and cannot be grouped later either"))

    queue = LabelQueue(store_root)
    written: list[dict[str, Any]] = []
    features: dict[str, dict[str, Any]] = {}
    for metric in sorted(best):
        mapped = PROPERTY_FOR_METRIC.get(metric)
        if mapped is None:
            continue
        value = best[metric]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        name, kind, unit = mapped
        # THE REPLICATE SPREAD (backlog 145), off `md_label.json` and under the value-match
        # guard. Until 2026-12-03 every row reached the corpus `sigma=None, replicates=1`,
        # which is the whole stated reason the MD baseline is three replicates at 5 ns rather
        # than one at 15: the project paid 3x for a number nothing recorded. Model B's
        # heteroscedastic NLL is fitted against it and `acquisition.rank` REFUSES a candidate
        # without one, so its absence is a silent floor on what the outer loop can rank.
        sigma, replicates, no_sigma = _spread_for(metric, float(value), spreads or {})
        record = LabelRecord(
            label_id=f"{node_id}-{metric}",
            kind=kind,
            design_campaign_id=design_campaign_id,
            node_id=node_id,
            property_name=name,
            value=float(value),
            produced_at=datetime.now(UTC).isoformat(),
            units=unit,
            sigma=sigma,
            replicates=replicates,
            protocol=protocol,
            source_job_id=source_job_id or None,
            # Backlog 186 step 4: the leg length ON the record, because `protocol` above is a
            # path that cannot tell 1 ns from 5 ns. `None` is "unrecorded", never "assume 1 ns".
            ns_per_leg=protocol_ns,
            timestep_fs=timestep_fs,
            frames_per_ns=frames_per_ns,
            metadata={
                "label_dir": label_dir,
                "reported_as": metric,
                # Why this row has no error bar, when it has none. The artifact's own words
                # where it has them -- at one replica it says "a spread needs two, and a label
                # with no sigma is what `acquisition.rank` refuses a candidate for" -- so a
                # reader of the corpus learns it from the row rather than from a log that is
                # gone. Absent entirely when a sigma IS attached, like `ungrouped_reason`.
                **({"no_sigma_reason": no_sigma} if no_sigma else {}),
                # **The two structures the row is about, by name and not by inference.** A
                # reader that had to work out which file a vector came from would be
                # re-deriving provenance the writer already knew.
                **({"scored_structure": scored_structure} if scored_structure else {}),
                **({"measured_structure": measured_structure} if measured_structure else {}),
                # `embedding`, `featuriser`, `featuriser_detail` and the measured
                # structure's own vector -- or nothing at all, with the reason logged.
                **_feature_metadata(name, scored_structure, measured_structure,
                                    pocket_selection, features),
                # `sequence`, `sequence_sha256`, `scaffold`, `grouping_rule` -- or
                # `ungrouped_reason`. Last, so a malformed caller cannot shadow them.
                **grouping,
            },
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
    structure_param: str = "",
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

    `structure_param` is the same `"<stage>.<key>"` shape and names where the
    chosen structure ITSELF goes — `MEASURED_PORT`'s file, not its directory.
    Empty, or with no `measured_structure` in the context, nothing is injected
    and the tool resolves the complex from the directory as it always has.

    `input_param` is `"<stage>.<key>"` in the label YAML's — the one
    place the design's output directory is injected, named in the config rather
    than guessed here.  Empty: nothing is injected, which is only useful for a
    smoke run where the label chain ignores the design's outputs.
    """
    stage, _, key = input_param.partition(".")
    structure_stage, _, structure_key = structure_param.partition(".")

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
        # The structure ITSELF, when the campaign knows which one it means. Boltz writes eight
        # models into `design_dir` and the adapter chose one by `complex_plddt`; without this
        # the tool searches that directory and takes whichever name matches first, which is
        # not a choice anybody made. Optional and INDEPENDENT of `input_param`: a campaign with
        # nothing to say injects nothing and the tool resolves the complex itself, as before.
        measured_structure = ctx.get("measured_structure")
        if structure_param and measured_structure:
            spec.params.setdefault(structure_stage, {})[structure_key] = measured_structure

        imp.narrow_budget(spec, ctx.get("spending_limit"))
        imp.fit_resources(spec, ctx.get("resources"))

        extra: dict[str, Any] = {
            "tag": ctx.get("tag", "collect"),
            "design_wf": ctx.get("design_wf"),
            "design_dir": design_dir,
            # Which design, inside that launch, this label is about (backlog 141).
            "node_id": ctx.get("node_id"),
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
                # ONE DESIGN, since 141: the corpus row and the `LabelRecord` must key on the
                # same identity or a reader cannot join them.
                "id": str(ctx.get("node_id") or ctx.get("design_wf") or spec.campaign_id),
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
                _label_dir = str(Path(run_root) / spec.campaign_id)
                extra["labels"] = write_label_records(
                    label_store,
                    dict(digest.best),
                    design_campaign_id=str(
                        ctx.get("design_campaign_id") or Path(design_dir).name),
                    # ONE DESIGN'S node id, not the design workflow's (backlog 141). The
                    # workflow id is the fallback for a context from before the selection
                    # existed, and it keeps `label_id` deterministic either way.
                    node_id=str(ctx.get("node_id") or ctx.get("design_wf")
                                or spec.campaign_id),
                    label_dir=str(Path(run_root) / spec.campaign_id),
                    protocol=spec_path,
                    source_job_id=os.environ.get("SLURM_JOB_ID", ""),
                    # The two structures the record's vectors come from (backlog 142).
                    scored_structure=str(ctx.get("scored_structure") or ""),
                    measured_structure=str(ctx.get("measured_structure") or ""),
                    # The grouping this design was given by its own launch's scaffold pass
                    # (backlog 143). Carried through the context rather than re-derived: one
                    # derivation of "the sequence of this design", and the controller
                    # re-groups the corpus from it before each round.
                    sequence=str(ctx.get("sequence") or ""),
                    scaffold=str(ctx.get("scaffold") or ""),
                    # The replicate spread, off this run's own `md_label.json` (backlog 145).
                    # Read from the label run directory rather than from the digest, because
                    # the sigma never reaches a digest: `as_task_result` reports it beside the
                    # metrics on purpose, and only metrics become node properties.
                    spreads=read_label_spreads(_label_dir),
                    # Backlog 186 step 4, off the SAME artifact and the same path as the
                    # spreads above -- not off `label_dir`, which is a different directory.
                    protocol_ns=read_label_protocol_ns(_label_dir),
                    # Read as a PAIR off the same artifact: a record that proves its timestep
                    # and not its frame rate would make a partial signature, and a partial one
                    # compares equal to another partial one.
                    **dict(zip(("timestep_fs", "frames_per_ns"),
                               read_label_sampling(_label_dir))),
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

#: The three models this campaign promotes, and therefore the three ROUND workflows it
#: declares (backlog 127 option 3, D3; the serving half left the campaign with asteer item
#: 175, and what stays a workflow is the decision to retrain).
#:
#: **`asteer.promotion.PROPERTIES_FOR_MODEL` is the authority and this is a copy**, because
#: `asteer` may not be imported at this module's scope -- the rule `steering.py` follows for
#: `asteer.fk`. A test asserts the two agree, which is the only thing that keeps a copy honest.
SURROGATE_MODELS = ("lig_anchor", "pocket_preorg", "aff_delta")

#: ~~The message name the controller sends to ask one surrogate for a training round.~~
#: **A round is a LAUNCH and no longer a message** (asteer item 175): there is no resident
#: workflow left to address, and a round is a unit of work with a cost, which is what AuCaM
#: schedules. Kept as the metric tag a round reports under, so a log or a summary written
#: before this change still groups with one written after it.
TRAIN_MESSAGE = "train"


def _stream_tasks(manager: Any, model_id: str) -> list[Any]:
    """This model's `StreamTask`s, or `[]` if the stream cannot be asked.

    Driver-side only. `StreamTask.__getstate__` nulls `task_fut` (`rome/stream.py:281-287`)
    because pickling it kills the Dragon dispatcher, so this must never run inside a task.
    """
    try:
        stream = getattr(manager, "stream", None)
        if stream is None:
            return []
        tasks = stream.tasks_for(model_id)
    except Exception:  # noqa: BLE001
        return []
    return list(tasks or [])


def _stream_future_states(manager: Any, model_id: str) -> str:
    """`PENDING`/`DONE`/`FAILED`/`CANCELLED` per replica, as one comma-joined string.

    Read from the futures, deliberately NOT from `report()["status"]`: see `watch_stream_tasks`
    for why the two disagree and why the disagreement is the interesting part.
    """
    states: list[str] = []
    for task in _stream_tasks(manager, model_id):
        fut = getattr(task, "task_fut", None)
        if fut is None:
            states.append("NO-FUTURE")
        elif not fut.done():
            states.append("PENDING")
        elif fut.cancelled():
            states.append("CANCELLED")
        elif fut.exception() is not None:
            states.append("FAILED")
        else:
            states.append("DONE")
    return ",".join(states)


_PROBE_POOL: Any = None
"""A thread the health poll may lose, so the campaign never loses the loop.

**ONE DEDICATED WORKER, NOT THE SHARED DEFAULT, AND THE REASON IS ARITHMETIC**
(asteer item 166). `asyncio.to_thread` runs on the default executor, and a call
that never returns strands the worker it is on; at this loop's 30 s poll the
default `min(32, cpu + 4)` pool is exhausted inside about twenty minutes of the
first hang, after which `to_thread` itself blocks the loop and the silence comes
back -- later, and indistinguishable from the one it was meant to prevent. A
dedicated single-worker pool is simply abandoned instead, and the campaign goes
on reaping with one fewer diagnostic.

Created lazily because importing this module must not cost a thread: the design
client imports it, and so does every test.
"""


def _probe_pool() -> Any:
    global _PROBE_POOL  # noqa: PLW0603 - one pool per process, by construction
    if _PROBE_POOL is None:
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

        _PROBE_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asd-probe")
    return _PROBE_POOL


async def probe_off_loop(fn: Any, *args: Any, what: str, timeout: float = 15.0) -> Any:
    """Call a blocking cross-process function without putting it on the event loop.

    **WHY A DIAGNOSTIC NEEDS THIS AT ALL** (asteer item 166). ROME's `Namespace`
    is a `MutableMapping`, so a shared-state read cannot be `await`ed and does not
    look like I/O at the call site: `Manager.report()` reads as a snapshot of local
    attributes and is a fan-out of cross-process round trips. On 2026-12-07 one of
    them stopped returning inside this campaign's event loop (job 25077309), and
    because every coroutine that logs or reaps lives on that loop, the campaign
    went quiet for 31 minutes while a finished `md_label.json` sat unreaped -- the
    round was missed by one label that was on disk.

    The scan that hung is gone (ROME publishes the depth from the task that pops
    the queue), **but why it never returned is NOT established**, and
    `Manager.report()` still reads the corpus counters across processes. So this
    bounds what is left: a hang costs one ERROR line and the loop keeps running.

    Returns `None` on timeout, having said so at ERROR.
    """
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.wait_for(
            loop.run_in_executor(_probe_pool(), lambda: fn(*args)), timeout)
    except TimeoutError:
        # Said explicitly, because the distinction is the whole finding: a slow
        # ddict and a stopped driver produced identical logs for six runs.
        log.error("[ASD] %s did not return within %.0fs -- the loop was NOT held, "
                  "the campaign is still running", what, timeout)
        return None


def watch_stream_tasks(manager: Any, model_id: str) -> int:
    """Log why each of this model's stream tasks ended. Returns how many are watched.

    **THE REASON A STREAM DIES HAS ALWAYS BEEN RECORDED -- JUST NEVER READ** (asteer item
    148). `rome/stream.py:453-458` keeps the submission future on each `StreamTask`;
    asyncflow's `handle_component_failure` builds the exception and calls
    `component_fut.set_exception(exception)`, then logs only `"%s failed"`. The backend task
    dict is not retained and `TaskFailed` telemetry carries `error_type="unknown"` with no
    message field, so **`fut.exception()` is the only retrieval point there is** -- and
    nothing in ROME or this campaign ever awaited, polled or called back that future. Jobs
    24974004 and 24981542 were both searched end to end for a traceback that never existed:
    what existed was an unread exception object.

    A **normal return is reported too, at ERROR**: a resident stream exists to outlive the
    campaign, so one that finishes has failed at its job even when it raises nothing.

    This is the pattern AuCaM already uses on its own background work -- `_retrieve` and
    `_on_done`'s `logger.error(..., exc_info=fut.exception())` in `src/aucam/campaign.py`.
    Retrieving the exception also stops Python reporting it as never retrieved at GC, which
    is the only other place it could have surfaced and did not.

    **This records the reason; it does not fix item 148**, whose cause stays unknown.
    """
    watched = 0
    for index, task in enumerate(_stream_tasks(manager, model_id)):
        fut = getattr(task, "task_fut", None)
        if fut is None or not hasattr(fut, "add_done_callback"):
            # A replica with no future is not an error here: `__getstate__` nulls it on any
            # copy that crossed a process boundary, and this is the wrong place to complain.
            log.debug("[ASD] %s: stream replica %d has no future to watch", model_id, index)
            continue

        def _done(f: Any, *, model: str = model_id, i: int = index) -> None:
            try:
                if f.cancelled():
                    log.warning("[ASD] %s: stream replica %d was CANCELLED", model, i)
                    return
                exc = f.exception()
            except Exception as read_exc:  # noqa: BLE001
                log.error("[ASD] %s: stream replica %d ended and its reason could not be "
                          "read: %s", model, i, read_exc)
                return
            if exc is not None:
                log.error("[ASD] %s: STREAM REPLICA %d DIED -- %s: %s", model, i,
                          type(exc).__name__, exc, exc_info=exc)
            else:
                log.error("[ASD] %s: stream replica %d RETURNED, but a resident stream is "
                          "meant to outlive the campaign", model, i)

        fut.add_done_callback(_done)
        watched += 1
    log.info("[ASD] %s: watching %d stream task future(s) for the reason they end",
             model_id, watched)
    return watched


def round_workflow(model_id: str) -> str:
    """The workflow name for one model's training round: `train_pocket_preorg`, and so on.

    **One rule rather than a table.** The controller addresses a workflow and the promotion gate
    judges a model; a lookup between the two names would be a second place for them to disagree,
    which is the shape of the hazard D1 names about promotion messages one layer along.

    ~~`surrogate_<model_id>`~~ until 2026-12-08. The name moved with the thing it names: a
    `surrogate_*` workflow was resident and served the model, and a resident workflow is
    charged for its wall, which killed the stream at thirty minutes (asteer item 175). What a
    campaign declares now is the ROUND, and the stream is `SurrogateService`, which has no
    workflow name because it is not a workflow. **A log from before that change says
    `surrogate_pocket_preorg` and is not this.**
    """
    return f"train_{model_id}"


def _prepend_pythonpath(entries: Sequence[str]) -> str:
    """Put `entries` at the front of `$PYTHONPATH`, keeping what is there. Idempotent.

    **`sys.path` IS NOT ENOUGH, AND THAT COST TWO ALLOCATIONS** (asteer item 148). A Dragon
    worker is a brand-new interpreter -- `dragon/native/process.py:454-464` exec's
    `sys.executable -c "... _dragon_native_python_process_main()"`, which cloudpickle-loads the
    target in a fresh process -- so there is NO FORK of the driver and an in-memory `sys.path`
    cannot cross. `$PYTHONPATH` can: every link of Dragon's process creation copies
    `os.environ` and neither strip list touches it (`runtime_env.py:228-256`,
    `localservices/server.py:1689-1702`), and it is one of only six variables Dragon forwards
    across its ssh hop (`launcher/wlm/ssh.py` `BASE_ENV_VARNAMES`).

    Idempotent because the caller is called more than once per campaign and a variable that
    grows on every call eventually stops being readable in a log.
    """
    existing = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    wanted = list(dict.fromkeys(entries))
    merged = wanted + [p for p in existing if p not in wanted]
    os.environ["PYTHONPATH"] = os.pathsep.join(merged)
    return os.environ["PYTHONPATH"]


def rome_example_dir(rome_root: str | None = None) -> str:
    """Put ROME's `small_molecule_binding` example on `sys.path` AND `$PYTHONPATH`.

    **The example is not an importable package**: ROME's `pyproject.toml` has
    `include = ["rome*"]`, so an editable install exposes `rome` and not `examples.impress.*`.
    `asteer/tests/m1/real_substrate.py` solved this first and this copies it -- put the checkout
    root AND the example directory on the path, which is the bare-import branch that
    `run_asd_surrogates_rome.py`'s own try/except already supports.

    **The two paths serve two different processes, and until 2026-12-04 only one was served.**
    `sys.path` is for THIS interpreter, which imports the runner and builds the stream config.
    `$PYTHONPATH` is for the FRESH interpreters Dragon exec's as workers, which must import the
    same modules to UNPICKLE the stream task -- `StreamConfig` carries `load_func` and
    `process_func` as module-level functions (`streams.py:186-212`, deliberately: *"a stream
    task crossing a process boundary has to import them by name"*), and cloudpickle sends those
    by REFERENCE, as module + qualname.

    **BOTH entries are needed and the failure only ever named the first.** The worker imports
    `examples.impress.small_molecule_binding.streams` from the checkout root, and bare
    `run_asd_surrogates_rome` from the example directory -- the latter because `load_kwargs`
    carries `build=preorg_build`, whose `__module__` is bare. Export only the root and the next
    run fails on the next name (asteer item 148).

    `$ASD_ROME_ROOT` wins, then `$ROME_DIR` (what `delta_env_setup.sh` actually exports), then
    `$WORK_DIR/ROME` (the five checkouts live there on Delta), then the sibling of this one. A
    missing example raises here rather than at `import`, because what a reader needs is which
    directories were looked in.

    **Call this BEFORE the execution backend is built.** Each link of Dragon's chain snapshots
    `os.environ` when it is created, so a `$PYTHONPATH` set afterwards reaches no worker.
    `run_campaign.py` calls it ahead of `backends(...)` for that reason.
    """
    candidates = []
    if rome_root:
        candidates.append(Path(rome_root))
    if env := os.environ.get("ASD_ROME_ROOT"):
        candidates.append(Path(env))
    # `delta_env_setup.sh` has always exported ROME_DIR and this function never read it, while
    # ASD_ROME_ROOT -- which it did read -- is exported by nothing in any of the five checkouts.
    if rome_dir := os.environ.get("ROME_DIR"):
        candidates.append(Path(rome_dir))
    if work := os.environ.get("WORK_DIR"):
        candidates.append(Path(work) / "ROME")
    candidates.append(Path(__file__).resolve().parents[3] / "ROME")
    for root in candidates:
        example = root / "examples" / "impress" / "small_molecule_binding"
        if example.is_dir():
            entries = (str(root), str(example))
            for entry in entries:
                if entry not in sys.path:
                    sys.path.insert(0, entry)
            _prepend_pythonpath(entries)
            return str(example)
    raise FileNotFoundError(
        "ROME's examples/impress/small_molecule_binding is in none of "
        f"{[str(c) for c in candidates]}; set $ASD_ROME_ROOT, $ROME_DIR or $WORK_DIR. The three "
        "surrogate workflows are ROME's trainers hosted on this campaign's engine (CON-1), so "
        "this campaign cannot run without that checkout."
    )


def seed_prior_version(model_id: str, registry_root: str) -> int | None:
    """Promote a flat prior when `model_id`'s registry has nothing promoted. Idempotent.

    Returns the version promoted, or `None` when something was already promoted -- which is
    the restart case and the retirement case at once: once a fitted version has been promoted
    this does nothing, for ever, without anybody editing a config.

    **It goes through the ordinary gate.** `asteer.promotion.decide` is asked with
    `allow_prior_model=True`, which is this campaign saying in its own code that it wants one,
    and the decision it returns is what `registry.promote` applies. Nothing here writes a
    pointer directly, so CON-6 is used rather than routed around: one concrete version, one
    decision id, and `rule=prior_model_allowed` in the log for anyone reading provenance later.

    **Only Model B has a prior**, because only Model B blocks a cold start: `preorg_score` is
    the design chain's last stage and its refusal is what makes the lineage unrankable. A
    campaign asking for one anywhere else is a config error and is refused by name rather than
    silently ignored.
    """
    from asteer.contracts import PromotionDecision  # noqa: PLC0415
    from asteer.promotion import PromotionBars, decide  # noqa: PLC0415
    from asteer.registry import ModelRegistry  # noqa: PLC0415

    from asteer.promotion import promotable_ids  # noqa: PLC0415

    # **Model B is served under one id per property since R2b**, so the set that may be seeded
    # is the trained id's expansion rather than the trained id itself. The refusal is kept and
    # rewritten rather than dropped: it is what stops a campaign quietly asking for a prior on
    # `aff_delta`, which has none, and it now also catches a per-property id that nothing
    # declares. **A cold start must fail HERE, by name, and not at the stream.**
    seedable = promotable_ids("pocket_preorg")
    if model_id == "pocket_preorg":
        raise ValueError(
            "seed_prior was asked for 'pocket_preorg', which is Model B's TRAINED id and no "
            f"longer a served one: since R2b it publishes under {list(seedable)}, each with "
            "its own promoted pointer. Seeding the trained id would promote a version no "
            "client asks for and leave the ones it does ask for cold. Its v1-v5 are kept "
            "readable as evidence and nothing publishes under it"
        )
    if model_id not in seedable:
        raise ValueError(
            f"seed_prior was asked for {model_id!r} and only {list(seedable)} have one. "
            "Model B is the design chain's last stage, so its refusal is what makes a cold "
            "lineage unrankable; A and C block nothing by being absent"
        )
    registry = ModelRegistry(registry_root)
    if (already := registry.promoted(model_id)) is not None:
        log.info("[ASD] %s: v%s is already promoted; no prior seeded",
                 model_id, already.version)
        return None

    from preorg_train_wrapper import write_prior  # noqa: PLC0415

    version = write_prior(registry_root, model_id)
    manifest = registry.read_manifest(model_id, version)
    decision = decide(manifest, bars=PromotionBars(allow_prior_model=True))
    if not decision.promoted:
        raise RuntimeError(
            f"the gate refused the prior it was asked for: {decision.outcome.value} "
            f"({decision.rule}) -- {decision.reason}"
        )
    registry.promote(PromotionDecision(
        decision_id=f"prior-{uuid.uuid4().hex[:12]}",
        model_id=model_id,
        to_version=version,
        outcome=decision.outcome,
        decided_at=datetime.now(UTC).isoformat(),
        rationale=decision.reason,
    ))
    log.info("[ASD] %s: promoted a flat prior as v%s (rule=%s) -- the loop has something to "
             "consult before the first label exists", model_id, version, decision.rule)
    return version


class SurrogateService:
    """The models this campaign scores against, served by the DRIVER and not by a workflow.

    **This was a resident AuCaM workflow until 2026-12-08, and the accounting is why it is not
    one any more** (asteer item 175). A workflow with no better source of truth is charged the
    resources it holds times the time it has run (`_charge_rate`, `src/aucam/campaign.py:59`),
    so `resources: {cpus: 8}` against `spending_limit: {cpu_hours: 4.0}` is a stream that dies
    at exactly thirty minutes -- job `25094107`, `cpu_hours=4.006 > 4`, `wall=1802.6s`, after
    which six design launches failed because every round on this arm ends in `preorg_score`.
    That is arithmetic, not a flake, and it is identical in production.

    **What AuCaM is for is the decision, and the decision stays**: *submit this model for
    retraining* is a finite workflow with a real cost (`make_round_block`), which is what a
    `spending_limit` can describe. Serving a model for the length of a job is not a unit of
    work with a cost; it is a service, and it belongs to whoever owns the allocation.

    **Three things make the split cheap, and all three were already true.** ROME's `Manager`
    says streams *"can equally be started later ... or omitted entirely by workflows that only
    want the data + training halves"*. `streams.load_promoted` *"takes the pointer as its
    authority and the handed path as a trigger only"*, so weights come from the registry on
    disk and a round in another process publishes into the same place. And `consumed/` is on
    disk while the corpus is a view rebuilt from it (backlog 143), so a round needs no state
    from this object.

    **The binding is still a reference, because this still runs in CM's process.** A Python
    workflow body never leaves it and IMPRESS runs every tool body as a local function task,
    so `preorg_score` and this service share an address space (item 149). What changes is that
    the binding now exists BEFORE the campaign starts, which removes 149's startup race rather
    than waiting it out -- `_await_stream` stays, and can now only fail because the service did.
    """

    def __init__(
        self,
        models: Sequence[str],
        *,
        label_store: str,
        registry_root: str,
        checkpoint_root: str,
        output_dir: str,
        min_samples: dict[str, int] | None = None,
        stream_gpus: int = 0,
        poll_interval_s: float = 30.0,
        # What the DESIGN client waits for one score, not what a round gets. Answers
        # `preorg_score`'s declared `walltime_s: 120` rather than `RomeSurrogateStream`'s own
        # default of 30s: a client that gives up before the task it runs inside is allowed to
        # finish turns a slow stream into a failed design (asteer item 149).
        stream_timeout_s: float = 110.0,
        # How long the HEALTH POLL may take before the loop gives up on it and carries on
        # (asteer item 166). Nothing waits on this answer: it is one log line, so the bound is
        # short. It is not `stream_timeout_s`, which is what a DESIGN waits for a score.
        stream_probe_timeout_s: float = 15.0,
        seed_prior: dict[str, bool] | None = None,
        rome_root: str | None = None,
    ) -> None:
        self.models = tuple(models)
        self.label_store = label_store
        self.registry_root = registry_root
        self.checkpoint_root = checkpoint_root
        self.output_dir = output_dir
        self.min_samples = dict(min_samples or {})
        self.stream_gpus = int(stream_gpus)
        self.poll_interval_s = float(poll_interval_s)
        self.stream_timeout_s = float(stream_timeout_s)
        self.stream_probe_timeout_s = float(stream_probe_timeout_s)
        self.seed_prior = dict(seed_prior or {})
        self.rome_root = rome_root
        self._surrogates: dict[str, Any] = {}
        self._bound: set[str] = set()
        self._served: dict[str, int] = {}
        self._last_status: dict[str, list[str] | None] = {}
        self._last_futures: dict[str, str | None] = {}

    # -- lifecycle ---------------------------------------------------------

    def _served_ids(self) -> tuple[tuple[str, str], ...]:
        """`(trained_id, served_id)` for every stream this service must bring up.

        **A model that trains once can be served under several ids since R2b**, one per
        property, each with its own registry pointer. `self.models` is the TRAINING unit --
        `run_campaign.surrogate_models` keeps a round and a stream in step through it -- so the
        expansion happens here rather than in the config, which would otherwise declare one
        round per property and have them refit each other's work.

        **The expansion is `asteer.promotion`'s.** A campaign that split ids itself would be a
        second place that can disagree with the gate, and an id the gate cannot judge is a cold
        start that fails one layer later instead of here ([210]).
        """
        from asteer.promotion import promotable_ids  # noqa: PLC0415

        return tuple((trained, served)
                     for trained in self.models
                     for served in promotable_ids(trained))

    @staticmethod
    def _per_model(cfg: dict[str, Any], trained_id: str, served_id: str, default: Any) -> Any:
        """A per-model config value, read for the SERVED id and then for the one that trains it.

        Both orders are wrong on their own. Reading only the served id would silently take the
        default for every property, so `min_samples: {pocket_preorg: 20}` would become 20 by
        accident rather than by configuration, and `seed_prior: {pocket_preorg: true}` would
        seed NOTHING -- the cold start again, from a config that looks correct. Reading only
        the trained id would make a per-property override impossible to express.
        """
        if served_id in cfg:
            return cfg[served_id]
        return cfg.get(trained_id, default)

    async def start(self, flow: Any) -> SurrogateService:
        """Bring every model's stream up and bind it, before the campaign exists.

        The engine is the campaign's own, handed to `CampaignManager(flow=...)` afterwards.
        **It cannot be a second engine over the same backend**: a backend's task-state
        callback is a single slot (`rhapsody/backends/base.py:119` assigns `_callback_func`,
        and `execution/dragon.py:459` has one too), so a second engine would silently take
        AuCaM's task events -- which is what its charging and telemetry read.
        """
        rome_example_dir(self.rome_root)
        import run_asd_surrogates_rome as asd  # noqa: PLC0415

        # Imported here rather than reached through `asd`: that module imports `streams`
        # inside its own functions, so it is not an attribute of it.
        import streams as rome_streams  # noqa: PLC0415
        from impress_a.tools import asteer_design_agents as design_client  # noqa: PLC0415

        for trained_id, model_id in self._served_ids():
            settings = asd.Settings(
                output_dir=self.output_dir,
                label_root=self.label_store,
                registry_root=self.registry_root,
                checkpoint_root=self.checkpoint_root,
                min_samples={model_id: int(self._per_model(self.min_samples, trained_id,
                                                           model_id, 20))},
                # NO `trainer_gpus`, and the omission is the point: `build_serving` never
                # calls `_trainers`, so a number here would be a trainer's demand stated
                # where no trainer runs. A round declares its own (`make_round_block`).
                trainer_gpus={},
                stream_gpus=self.stream_gpus,
                poll_interval=self.poll_interval_s,
            )
            # BEFORE `manager.start()`: the stream task resolves the promoted pointer when it
            # loads, so a version promoted afterwards is one the running stream will not serve
            # until something triggers a reload (item 164, proved by mutation).
            if self._per_model(self.seed_prior, trained_id, model_id, False):
                seed_prior_version(model_id, self.registry_root)

            s = asd.build_serving(flow, settings, model_id)
            await s.manager.start()
            self._surrogates[model_id] = s
            # THE EDGE THAT CLOSES THE LOOP, AND IT HAD NO PRODUCTION CALLER (item 149).
            # `preorg_score` asks `stream_for(model_id)` for the stream serving Model B;
            # nothing in five checkouts ever called `bind_stream`, so job 24974004 aborted
            # with "no stream bound" WHILE ROME WAS SERVING.
            design_client.bind_stream(
                model_id, rome_streams.RomeSurrogateStream(
                    s.manager.stream, model_id, timeout=self.stream_timeout_s))
            self._bound.add(model_id)
            self._served[model_id] = self._promoted_version(model_id)
            log.info("[ASD] %s: stream bound for the design client (timeout %.0fs), serving "
                     "promoted v%d -- the campaign has not started yet",
                     model_id, self.stream_timeout_s, self._served[model_id])
            watch_stream_tasks(s.manager, model_id)
        return self

    async def poll(self) -> None:
        """Run `poll_once` until cancelled. The driver holds this as a task beside the run."""
        while True:
            await self.poll_once()
            await asyncio.sleep(self.poll_interval_s)

    async def stop(self) -> None:
        """Unbind every model and wind its manager down. Safe to call twice."""
        from impress_a.tools import asteer_design_agents as design_client  # noqa: PLC0415

        for model_id, s in list(self._surrogates.items()):
            # Unbound before the manager stops: a binding that outlived its stream would hand
            # the design client a handle whose task is gone, and a timeout is a worse answer
            # than a refusal that names the model.
            if model_id in self._bound:
                design_client.unbind_stream(model_id)
                self._bound.discard(model_id)
            try:
                await asyncio.wait_for(s.manager.stop(), timeout=30.0)
            except TimeoutError:
                # `_rome_round`'s reason: a teardown that hangs on the way out would put the
                # campaign back exactly where the bound just rescued it from.
                log.error("[ASD] %s: ROME manager did not stop within 30s -- abandoning it",
                          model_id)
            except Exception as exc:  # noqa: BLE001
                log.error("[ASD] %s: ROME manager did not stop cleanly: %s", model_id, exc)
            self._surrogates.pop(model_id, None)

    # -- what the controller asks ------------------------------------------

    def serving(self, model_id: str) -> bool:
        """Whether this model's stream is bound AND can still be asked.

        **Bound is not the same as answerable, and that distinction is new here** (item 175,
        decision 3). The resident block logged a dead stream at ERROR and left the binding in
        place; a campaign could therefore spend its whole remaining wall discovering, one
        design launch at a time, that the handle it holds has no task behind it. `poll_once`
        unbinds when every replica has ended, so after that this is the honest answer and the
        controller can end the campaign on it.

        **It answers for a TRAINED id too, and that is not a convenience** (S1b, measured by
        job `25392277`). The controller asks `scorer_available(scorer_model)`, and
        `scorer_model` is read off the DESIGN SPEC, which names `pocket_preorg` -- the model
        the chain scores against. Since R2b nothing is bound under that id, so this returned
        False, `_scorer_is_gone` correctly concluded the arm had lost its scorer, and the
        campaign ended on **cycle one** with both streams healthy. The guard was right; the
        question was stale.

        **EVERY served id, not any.** A design round's `preorg_score` asks for all of them and
        refuses if one is missing, so a model half-bound is a model that cannot finish a round
        -- which is exactly the state item 175 exists to end a campaign on.
        """
        if model_id in self._bound:
            return True
        from asteer.promotion import promotable_ids  # noqa: PLC0415

        served = promotable_ids(model_id)
        if served == (model_id,):
            return False
        return all(sid in self._bound for sid in served)

    # -- the poll ----------------------------------------------------------

    async def poll_once(self) -> None:
        for model_id, s in list(self._surrogates.items()):
            await self._report_health(model_id, s)
            await self._republish_promoted(model_id, s)

    async def _report_health(self, model_id: str, s: Any) -> None:
        """One line per change: what the stream says about itself and what its futures say.

        Both, because they disagree and the disagreement is the finding (item 148): `status`
        is written INSIDE the task body (`rome/stream.py:808`), while the driver writes
        `STARTING` BEFORE submitting it (`:517`), so a task that dies before its body runs
        leaves `['STARTING']` there for ever. The pair `futures=FAILED status=['STARTING']`
        says the body never ran.

        **And the probe is off the loop and bounded** (item 166). The scan that hung is gone --
        ROME publishes the queue depth from the task that pops it -- but `Manager.report()`
        still reads the corpus counters across processes and WHY the first scan never returned
        is not established, so what remains is bounded rather than trusted.
        """
        try:
            report = await probe_off_loop(
                s.manager.report, what=f"{model_id}: manager.report()",
                timeout=self.stream_probe_timeout_s)
            health = ((report or {}).get("streams") or {}).get(model_id) or {}
            status = list(health.get("status") or [])
            futures = _stream_future_states(s.manager, model_id)
            if status != self._last_status.get(model_id) or futures != self._last_futures.get(
                    model_id):
                level = (log.info if status == ["RUNNING"] and "FAILED" not in futures
                         else log.error)
                # `pending` is what a replica last SAW, so the line carries its age: "0
                # pending" from a task that has never claimed is not the same claim as "0
                # pending" measured a second ago, and a number that cannot say which is how
                # a diagnostic misleads.
                seen_at = health.get("pending_observed_at")
                age = ("never" if not seen_at
                       else "%.0fs ago" % max(0.0, time.time() - float(seen_at)))
                level("[ASD] %s: stream status %s futures %s -- %d task(s), %d pending (%s), "
                      "published v%d", model_id, status or "none", futures or "none",
                      int(health.get("tasks", 0) or 0),
                      int(health.get("pending", 0) or 0), age,
                      int(health.get("model_version", 0) or 0))
                self._last_status[model_id] = status
                self._last_futures[model_id] = futures
            self._unbind_if_dead(model_id, s, futures)
        except Exception as exc:  # noqa: BLE001
            # A diagnostic must never be the thing that ends a run.
            log.debug("[ASD] %s: stream status unavailable: %s", model_id, exc)

    def _unbind_if_dead(self, model_id: str, s: Any, futures: str) -> None:
        """Release the binding once no replica can serve a request.

        Only when EVERY replica has ended, and only when there was at least one to read: a
        single sick replica in a group still answers, and `_stream_future_states` returns ""
        for a stream it could not ask at all, which is not evidence that it died.
        """
        if model_id not in self._bound or not futures:
            return
        states = futures.split(",")
        if any(state in ("PENDING", "NO-FUTURE") for state in states):
            return
        from impress_a.tools import asteer_design_agents as design_client  # noqa: PLC0415

        design_client.unbind_stream(model_id)
        self._bound.discard(model_id)
        log.error("[ASD] %s: EVERY STREAM REPLICA HAS ENDED (%s) -- unbound, so a design "
                  "launch refuses by name instead of timing out, and the campaign can stop "
                  "rather than spend its wall discovering this one launch at a time",
                  model_id, futures)

    async def _republish_promoted(self, model_id: str, s: Any) -> None:
        """Tell a running stream that a newer version has been promoted.

        **No new mechanism**: `Trainer._publish` (`rome/trainer.py:484`) made a checkpoint
        visible by writing `MODEL_VERSION_KEY` into the manager namespace, and `StreamTask`
        reads it there (`rome/stream.py:423`) to decide whether to reload. With training in a
        separate workflow nothing writes that key any more, so the service writes it from the
        registry -- which is the authority anyway, since `load_promoted` *"takes the pointer
        as its authority and the handed path as a trigger only"*.

        `MODEL_PATH_KEY` is deliberately NOT written: `surrogate_stream` sets the stream's
        path to the registry root once, at startup, and it never moves -- so `_publish`'s own
        ordering rule, *"the path is written before the version is bumped, so a stream task
        that notices the new version always finds a valid path behind it"*, is satisfied by a
        path that was there first and does not change.

        Off the loop, through the same bound as the health poll: it is a driver-side
        cross-process write, which is the class item 166 is about.
        """
        version = self._promoted_version(model_id)
        if version <= self._served.get(model_id, 0):
            return
        from rome import MODEL_VERSION_KEY  # noqa: PLC0415

        def _write() -> int:
            s.manager.ns[MODEL_VERSION_KEY] = int(version)
            # Returned rather than written and forgotten: `probe_off_loop` reports a timeout
            # as `None`, so a call that also returned `None` could not be told from one that
            # never came back.
            return int(version)

        if await probe_off_loop(
                _write, what=f"{model_id}: publishing promoted v{version} to the stream",
                timeout=self.stream_probe_timeout_s) is None:
            # It said so at ERROR already. `_served` only advances on a write that returned,
            # so the next poll tries again and a timeout costs one poll interval.
            return
        self._served[model_id] = version
        log.info("[ASD] %s: promoted v%d announced to the stream -- it reloads from the "
                 "registry on its next pass", model_id, version)

    def _promoted_version(self, model_id: str) -> int:
        """The version the registry says to serve, or 0 when nothing is promoted."""
        try:
            from asteer.registry import ModelRegistry  # noqa: PLC0415

            promoted = ModelRegistry(self.registry_root).promoted(model_id)
        except Exception as exc:  # noqa: BLE001
            log.debug("[ASD] %s: promoted pointer unreadable: %s", model_id, exc)
            return self._served.get(model_id, 0)
        return int(getattr(promoted, "version", 0) or 0)


def _seed_trainer_version(s: Any, model_id: str, registry_root: str) -> int:
    """Tell a round's fresh trainer what the newest published version is.

    `Trainer.model_version` is *"the version of the newest published checkpoint"*
    (`rome/trainer.py:547`), read from the manager namespace, and `_publish` numbers the next
    checkpoint `model_version + 1` (`:351`). That held while the trainer was RESIDENT: one
    namespace lived for the whole campaign and the counter advanced with it.

    Item 175 made training a finite per-round workflow, so `build_training` allocates a fresh
    namespace every round and the counter reads 0 every time -- job `25108025` logged
    `published v1` twice while the registry correctly wrote v1 and v2, because the two numbers
    come from different places. `preorg_train_wrapper._next_version` reads the registry on
    disk (`max(versions) + 1`) and `registry.publish` refuses a duplicate, so the ARTIFACTS
    were never at risk; what was wrong is every number ROME derives from its own counter --
    the round's log line, which reads `s.recorder.version`, and `MODEL_VERSION_KEY`, which is
    the stream's reload signal.

    So the registry is the authority here too, exactly as it is for `_republish_promoted`.
    Seeded BEFORE `start_training`, because `_publish` reads the counter when it numbers the
    checkpoint. Never fatal: a round that trains and publishes under a wrong log number beats
    no round, and the registry is what the gate reads.

    **On the loop, and NOT bounded like `_republish_promoted` is -- the asymmetry is
    deliberate.** This is one local filesystem read plus one namespace write, in a block that
    already calls `asd.refresh(s)` unbounded four lines above and whose whole body is a
    workflow running in CM's own process. Bounding this one line while the corpus rebuild
    beside it is unbounded would buy nothing and claim something. Item 166's rule is narrower
    than *"no ddict call on the loop"*: it moved the health poll off because `pending` is read
    across a **concurrent popper**, which is the condition `claim()` creates and which does
    not hold for a per-round manager's own namespace.
    """
    try:
        from asteer.registry import ModelRegistry  # noqa: PLC0415
        from rome import MODEL_VERSION_KEY  # noqa: PLC0415

        existing = ModelRegistry(registry_root).versions(model_id)
        latest = max(existing) if existing else 0
        if latest:
            s.manager.ns[MODEL_VERSION_KEY] = int(latest)
        log.info("[ASD] %s: trainer seeded at the registry's newest version v%d",
                 model_id, latest)
        return int(latest)
    except Exception as exc:  # noqa: BLE001
        log.error("[ASD] %s: could not seed the trainer's version from the registry at %s: "
                  "%s -- the round still runs and the registry still numbers the artifact",
                  model_id, registry_root, exc)
        return 0


def make_round_block(
    model_id: str,
    *,
    label_store: str,
    registry_root: str,
    checkpoint_root: str,
    output_dir: str,
    min_samples: int = 20,
    trainer_gpus: int = 1,
    poll_interval_s: float = 30.0,
    round_timeout_s: float = 1800.0,
    rome_root: str | None = None,
):
    """ONE training round for one model, as a finite workflow (asteer item 175).

    **This is the decision AuCaM is for.** The controller asks for a round -- *"due is a
    count, deliberately"* (`controller.py`) -- and a round is a unit of work with a cost, a
    wall and an end, which is what a `spending_limit` can describe. Serving the model between
    rounds is not, and is `SurrogateService`'s.

    **It needs no state from the service and keeps none between rounds.** `refresh` rebuilds
    this model's corpus from the label store in full, because *"the store is the corpus; the
    DataManager is a materialised view of it"* (backlog 143), and `consumed/` persists on
    disk, so a round that is a separate workflow -- or a separate job -- is the ordinary case
    rather than a recovery path. The version it publishes reaches the running stream through
    the registry, which `load_promoted` already treats as the authority.

    **Rebuilt immediately before the round, and that ordering is backlog 143's.** The
    controller re-groups the whole corpus on disk before asking; `DataManager` REJECTS a
    duplicate rather than updating it, so a record an earlier round consumed would keep its
    old cluster id and this round would split over a mixture of two groupings.

    **It reports what it spent.** AuCaM prefers a workflow's own figure to resources x time
    (`_spent_so_far`), and a round that reports its GPU-hours is charged for the round instead
    of for the slot -- which is the whole complaint item 175 is about, answered at the other
    end as well.
    """

    async def train_round(reporter: Any, context: dict | None = None, flow: Any = None) -> None:
        rome_example_dir(rome_root)
        import run_asd_surrogates_rome as asd  # noqa: PLC0415

        ctx = context or {}
        settings = asd.Settings(
            output_dir=output_dir,
            label_root=label_store,
            registry_root=registry_root,
            checkpoint_root=checkpoint_root,
            min_samples={model_id: int(min_samples)},
            trainer_gpus={model_id: int(trainer_gpus)},
            # NO `stream_gpus`: `build_training` starts no stream, and a number here would
            # describe one that does not exist.
            poll_interval=float(poll_interval_s),
        )
        base = {"tag": "train", "model_id": model_id, "workflow": round_workflow(model_id)}
        started = time.time()
        cpus = float((ctx.get("resources") or {}).get("cpus", 0) or 0)

        def _billed(extra: dict[str, Any]) -> dict[str, Any]:
            """The round's own cost, so AuCaM charges it rather than estimating it."""
            hours = max(0.0, time.time() - started) / 3600.0
            return {**base, **extra,
                    "cpu_hours": round(cpus * hours, 6),
                    "gpu_hours": round(float(trainer_gpus) * hours, 6)}

        s = asd.build_training(flow, settings, model_id)
        await s.manager.start()
        try:
            try:
                rebuilt = asd.refresh(s)
                log.info("[ASD] %s: corpus rebuilt from the store: %d row(s), %d accepted",
                         model_id, rebuilt["store_rows"], rebuilt["accepted"])
            except Exception as exc:  # noqa: BLE001
                # Never fails a round on its own: a round on a stale grouping beats no round,
                # and a fresh manager with an empty corpus is caught by the count below.
                log.error("[ASD] %s: could not rebuild the corpus from the store: %s",
                          model_id, exc)
            rows = int(getattr(s.manager.data, "total_count", 0) or 0)
            if not rows:
                log.warning("[ASD] %s: the store holds nothing this model has not trained on "
                            "-- no round", model_id)
                await reporter.emit(score=0.0, metrics=_billed(
                    {"corpus": 0, "status": "stopped", "reason": "nothing_owed"}))
                return
            # Item 178, and it goes HERE rather than at `build_training`: the counter is
            # read when `_publish` numbers the checkpoint, and a round that returns
            # `nothing_owed` above should not pay for a registry read it will not use.
            _seed_trainer_version(s, model_id, registry_root)
            timed_out = False
            try:
                await asyncio.wait_for(
                    s.manager.start_training(force=True), timeout=round_timeout_s)
            except TimeoutError:
                # Bounded for `_rome_round`'s reason: in M2 (job 24534359) a round never
                # completed and the campaign sat on it to the 4-hour wall, spending 16
                # GPU-hours on about two seconds of work, with nothing logged.
                timed_out = True
                log.error("[ASD] %s: a round did not finish within %.0fs", model_id,
                          round_timeout_s)
            version = int(getattr(s.recorder, "version", 0) or 0)
            log.info("[ASD] %s: round over -- corpus %d, published v%d%s", model_id, rows,
                     version, " (TIMED OUT)" if timed_out else "")
            await reporter.emit(
                score=0.0 if timed_out else 1.0,
                metrics=_billed({
                    "corpus": rows,
                    "published_version": version,
                    "rounds_completed": int(
                        getattr(s.manager.trainer, "rounds_completed", 0) or 0),
                    "status": "stopped",
                    "round_timeout": timed_out,
                }),
            )
        finally:
            try:
                await asyncio.wait_for(s.manager.stop(), timeout=30.0)
            except TimeoutError:
                log.error("[ASD] %s: ROME manager did not stop within 30s after its round "
                          "-- abandoning it", model_id)

    return train_round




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
