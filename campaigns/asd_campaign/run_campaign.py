"""Run the ASD campaign: design -> label -> promote what a trainer published.

    # laptop, nothing real: IMPRESS's mock chain
    python run_campaign.py \
        --design-spec $WORK_DIR/IMPRESS/agent/campaigns/mock-small-molecule-binding.yaml \
        --label-spec  $WORK_DIR/IMPRESS/agent/campaigns/mock-small-molecule-binding.yaml \
        --label-store _asd/labels

    # Delta
    python run_campaign.py \
        --design-spec $WORK_DIR/IMPRESS/agent/campaigns/delta-small-molecule.yaml \
        --label-spec  $WORK_DIR/IMPRESS/agent/campaigns/delta-label.yaml

~~design -> label -> ROME fine-tune -> promote~~ -- **struck 2026-12-02, backlog 127**: this
campaign declares two workflows and no training round. It writes `LabelRecord`s into the
`asteer.labels` queue at `--label-store`, and
`ROME/examples/impress/small_molecule_binding/run_asd_surrogates_rome.py` -- a resident
service with three `rome.Manager`s over one engine -- consumes them and publishes
**unpromoted** versions through `asteer.registry`. The controller's job with a model is to
promote one, which it does through `asteer.promotion.decide` and a `PromotionDecision`
(EIII.2). **Starting that service beside this campaign is a `delta_sbatch.sh` question and is
HPC-only** (backlog 129).

AuCaM owns the engine and passes it to every workflow (`flow=`) — see README.md.
"""

from __future__ import annotations

import argparse
import asyncio
import faulthandler
import logging
import os
import signal
import sys
from contextlib import suppress
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from steering import SteeringController  # noqa: E402

from aucam import (  # noqa: E402
    CampaignBudget,
    CampaignManager,
    CampaignSpec,
    WorkflowConfig,
)

from controller import AsdPolicy  # noqa: E402
from workflows import (  # noqa: E402
    DEFAULT_TOP_K,
    SURROGATE_MODELS,
    SurrogateService,
    make_design_block,
    make_label_block,
    make_round_block,
    rome_example_dir,
    round_workflow,
    scorer_for,
    validate_label_wiring,
)

log = logging.getLogger("asd")

# `%(process)d` is not decoration.  Under Dragon the campaign's log stopped dead
# partway through two jobs, and "did the rest of it happen in another process?"
# could not be answered from the file, which is how a wrong diagnosis gets made.
LOG_FORMAT = "%(asctime)s %(levelname)-7s %(process)d %(name)s: %(message)s"


def default_run_root() -> str:
    """`_asd/runs/<job>` -- the run root a launch gets when nobody passes `--run-root`.

    **A JOB LEVEL, AND NOT FOR COLLISION AVOIDANCE** (asteer item 151). After IMPRESS's J4
    fix a task's working directory sits under the run root, in `<campaign_id>` then `work`, and
    `make_design_block` already gives every launch a `campaign_id` ending in
    `uuid4().hex[:8]`, so two jobs cannot land in one directory whether or not this exists.

    What it buys is that the guarantee stops depending on one launcher passing the right
    flag. `delta_sbatch.sh` exports `ASD_ROOT=.../asd-runs/${SLURM_JOB_ID:-local}` and passes
    `${ASD_ROOT}/runs` explicitly; every OTHER way of starting this campaign -- a developer
    running `run_campaign.py` by hand, a future launcher, a test harness -- took the bare
    `_asd/runs` and had no job level at all. Now one job's trees sit together and a stray
    tree names the job that made it.

    An explicit `--run-root` is left exactly as given, so Delta's path gains no second
    segment.
    """
    job = os.environ.get("SLURM_JOB_ID") or f"local-{os.getpid()}"
    return str(Path("_asd") / "runs" / job)


def _attach_log_file(path: str, level: int) -> None:
    """Add a `FileHandler` for `path` to the root logger, if one is not there.

    Called twice: once at startup, once after the execution backend is up.  The
    second call is the one that matters.  Dragon's own logging setup runs while
    the backend is being built, and anything that calls `basicConfig(force=True)`
    or re-levels the root logger would silently take this handler with it --- in
    jobs 24692415 and 24693358 every record after Dragon's handshake went
    missing, from both this file and the job's stderr.

    Re-asserting is cheap and idempotent, so it is done unconditionally rather
    than only when the handler has actually gone.
    """
    root = logging.getLogger()
    target = os.path.abspath(path)
    if not any(
        isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None) == target
        for h in root.handlers
    ):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, mode="a", encoding="utf-8")
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        root.addHandler(handler)
    # A handler cannot see what the logger filtered out first, so the level is
    # half of the repair and the handler is the other half.
    if root.level > level or root.level == logging.NOTSET:
        root.setLevel(level)


#: Held at MODULE scope on purpose, and it is the whole of criterion 2. `faulthandler` keeps
#: the file DESCRIPTOR, not the object: let the object fall out of scope and CPython closes the
#: fd under it, so the timer goes on firing into a closed file and the instrument looks armed in
#: the log and writes nothing. That failure mode is indistinguishable from the thing it was
#: installed to measure, which is why it has a comment rather than a line.
_STACK_DUMP: Any = None

#: The periodic dump is OPT-IN and off by default, and the number is what the variable carries.
#: Backlog 176: the repeat timer walks every Python thread's frame chain while those threads run
#: -- `_Py_DumpTracebackThreads(current_tstate=0x0)` is CPython's marker for *holding no GIL*,
#: which is the feature that lets it dump a deadlocked process and the reason it races a running
#: one. Over the only two runs that carried it, **111 complete dumps, one fatal**: job `25094107`
#: read a NULL `co_linetable` on the 52nd and died nine minutes from its wall. The same shape is
#: opt-in one checkout over, at `IMPRESS/agent/scripts/delta_run_campaign.py` under
#: `IMPRESS_A_DUMP_AFTER_S`. Set this only for a run whose purpose is the sampling.
DUMP_EVERY_ENV = "ASD_DUMP_EVERY_S"


def arm_stack_dumps(path: str, seconds: float | None = None) -> str:
    """Arm every-thread stack dumps **on SIGUSR1**, for the whole run (backlog 166, 176).

    A C signal handler, so it fires while the interpreter is blocked -- which is the condition
    in question -- and `py-spy` is **not** in `ve/asd_campaign`, so nothing here may plan on it.
    `delta_sbatch.sh`'s watchdog sends the signal when `campaign.log` stops growing, so the
    frames are walked **once per observed stall** rather than sixty times an hour.

    Armed unconditionally, including on a laptop with no `--log-file`, because an instrument that
    is switched on when somebody suspects a problem is one that is never on when a problem
    appears. `enable()` costs nothing at all: it fires on a REAL fault and never walks a live
    frame. `exit=False`: this REPORTS, it does not decide the run is over.

    **`chain=False`, and that is not a style choice -- it is the difference between a dump and a
    kill.** `chain=True` calls the PREVIOUS disposition after dumping, and with no previous
    handler that disposition is `SIG_DFL`, whose default action for `SIGUSR1` is *terminate*.
    Measured, both ways, in a child: `chain=True` dies `rc=138` (128 + 10) and `chain=False`
    survives. So a watchdog signal sent to a stalled driver would have written the stack and
    then killed the run -- backlog 176 a fourth time, through the fix for it.
    `IMPRESS/agent/scripts/delta_run_campaign.py:140` carries `chain=True` and is latently
    exposed the same way; nothing sends it the signal today.

    **And `RADICAL_DEBUG` is named**, because `radical/utils/debug.py:464`-`:465` installs its
    own `SIGUSR1` handler under that variable and prints to **stdout** rather than here: a
    silent clobber that looks exactly like an armed instrument writing nothing, which is this
    row's own failure mode. With `chain=False` that handler is replaced rather than chained to,
    which is the safe direction.

    Returns where the dumps go, so the caller can say it in the log -- an instrument nobody can
    find the output of has not been installed.
    """
    global _STACK_DUMP
    target = "stderr"
    stream = sys.stderr
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Line-buffered and append: a dump interrupted by the wall should still be on disk, and
        # a restart into the same file must not truncate what the previous attempt captured.
        _STACK_DUMP = open(path, "a", buffering=1, encoding="utf-8")
        stream = _STACK_DUMP
        target = path
    faulthandler.enable(file=stream, all_threads=True)
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(
            signal.SIGUSR1, file=stream, all_threads=True, chain=False
        )
        target = f"{target} (on SIGUSR1)"
    if os.environ.get("RADICAL_DEBUG"):
        logging.getLogger("asd").warning(
            "RADICAL_DEBUG is set: radical.utils installs its own SIGUSR1 handler and prints "
            "to stdout, so stack dumps may not reach %s",
            target,
        )
    if seconds is None:
        seconds = float(os.environ.get(DUMP_EVERY_ENV, "0") or 0)
    if seconds > 0:
        # Opt-in only. See DUMP_EVERY_ENV: one run in two, measured.
        faulthandler.dump_traceback_later(seconds, repeat=True, file=stream, exit=False)
        target = f"{target} + every {seconds:g}s"
    return target


def disarm_stack_dumps() -> None:
    """Make a late `SIGUSR1` a no-op, once the campaign and the service are done.

    **`SIG_IGN`, not `faulthandler.unregister`**: the default disposition of `SIGUSR1` is
    *terminate*, so unregistering would turn a watchdog signal arriving during Dragon's teardown
    into a kill -- which is backlog 176's own `FAILED 245:0` wearing a different hat. The cost is
    that a stall in that last teardown is not diagnosable; the work is on disk by then.
    """
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)


def _describe_log_sinks() -> str:
    """Where the log is actually going, named rather than assumed."""
    root = logging.getLogger()
    sinks = []
    for h in root.handlers:
        where = getattr(h, "baseFilename", None) or getattr(
            getattr(h, "stream", None), "name", "?"
        )
        sinks.append(f"{type(h).__name__}({where})")
    return (
        f"pid={os.getpid()} root.level={logging.getLevelName(root.level)} "
        f"handlers=[{', '.join(sinks) or 'NONE'}]"
    )

HERE = Path(__file__).parent
DEFAULT_CONFIG = HERE / "campaign_configs" / "campaign.yaml"


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as fh:
        return yaml.safe_load(fh) or {}


def _promotion_policy(cfg: dict[str, Any], run_root: str) -> dict[str, str]:
    """`registry_root` and `model_id` for the promotion handler, refused here or nowhere.

    **At load, for backlog 112's reason.** A campaign that discovers it cannot promote once an
    allocation exists is a campaign that designs, labels and trains to the wall and promotes
    nothing, which is what 112 was: the label wiring was wrong in four ways and every one of
    them surfaced as a per-label warning. So a `promotion` block that cannot name a model the
    gate knows is a startup error with both lists in the message.

    **`model_id` has no default and `registry_root` has one.** The root is a directory this
    campaign owns -- `<run_root>/registry` unless the config says otherwise, and the same
    directory `$ASD_REGISTRY_ROOT` names for the ROME side -- while the model is a scientific
    choice: the gate refuses a version trained on a property its model may not be promoted
    for, so a wrong `model_id` refuses every candidate with a message about data.

    **Omitting the block entirely is allowed and means "promote nothing".** That is the honest
    default for a campaign whose own training round publishes a checkpoint path rather than a
    manifest (backlog 127): the handler then records `handler_not_configured` every trial
    instead of a promotion nobody could justify.
    """
    block = cfg.get("promotion")
    if not block:
        # REQUIRED SINCE BACKLOG 127, where it was optional one episode ago. Promoting is now
        # the only thing this controller does with a model -- it does not train and it does
        # not trial -- so a config that cannot name one is a campaign that will design, label
        # and promote nothing, which is 112's failure wearing a different hat.
        raise ValueError(
            "the campaign config has no `promotion` block, and since backlog 127 promoting is "
            "the only thing this controller does with a model: it declares no train workflow. "
            "Name `promotion.model_id` (one of asteer.promotion.PROPERTIES_FOR_MODEL) and, if "
            "it is not <run_root>/registry, `promotion.registry_root`."
        )
    if not isinstance(block, dict):
        raise ValueError("`promotion` in the campaign config has to be a mapping")
    model_id = str(block.get("model_id") or "").strip()
    if not model_id:
        raise ValueError(
            "`promotion.model_id` is not set; there is no default that could be right, "
            "because the gate refuses a version trained on a property its model may not be "
            "promoted for and a wrong id would refuse every candidate for the wrong reason"
        )
    from asteer.promotion import PROPERTIES_FOR_MODEL  # noqa: PLC0415

    if model_id not in PROPERTIES_FOR_MODEL:
        raise ValueError(
            f"`promotion.model_id` is {model_id!r}, which `asteer.promotion` does not know; "
            f"it knows {sorted(PROPERTIES_FOR_MODEL)}"
        )
    # THREE SOURCES, AND THE MIDDLE ONE WAS MISSING UNTIL 2026-12-03 (asteer item 144).
    # The docstring above has said since backlog 112 that the root is "the same directory
    # `$ASD_REGISTRY_ROOT` names for the ROME side", and it was not: this line read the config
    # or `<run_root>/registry` and consulted no environment, while
    # `run_asd_surrogates_rome.py:181` publishes every ModelManifest into $ASD_REGISTRY_ROOT.
    # A campaign would therefore promote inside a registry NOBODY PUBLISHES INTO, and the gate
    # would be handed no candidate at all -- INSUFFICIENT_EVIDENCE about a corpus that was
    # never the problem. `workflows.apply_model:352` already read the variable, so the design
    # half resolved against one registry and the promoting half against another.
    #
    # The config wins, because a config that names a root means it; the per-run default is
    # last, because it is the only one of the three that nothing outside this process can see.
    # Same order and same reasoning as `--label-store`'s default below.
    root = str(block.get("registry_root") or "").strip()
    shared = os.environ.get("ASD_REGISTRY_ROOT", "").strip()
    return {
        "registry_root": root or shared or str(Path(run_root) / "registry"),
        "model_id": model_id,
    }


def surrogate_models(cfg: dict[str, Any], args: argparse.Namespace) -> tuple[str, ...]:
    """Which models this run brings up. `--surrogates` wins over the config.

    Lifted out of `build_spec` by asteer item 175, because two things now need it and they
    must not be able to disagree: the ROUND workflows the campaign declares, and the SERVICE
    the driver starts beside it. A model with a round and no stream would train something
    nothing serves; a stream with no round would serve something nothing retrains.
    """
    surrogate_cfg = cfg.get("surrogates") or {}
    chosen = tuple(args.surrogates.split(",")) if args.surrogates else tuple(
        surrogate_cfg.get("models") or SURROGATE_MODELS)
    if unknown := [m for m in chosen if m not in SURROGATE_MODELS]:
        raise ValueError(
            f"surrogates {unknown} are not models this project trains; it trains "
            f"{list(SURROGATE_MODELS)} (D1), and `ligandmpnn` is a stage called at fixed weights"
        )
    return chosen


def build_service(cfg: dict[str, Any], args: argparse.Namespace) -> SurrogateService:
    """The inference service the DRIVER owns, not a workflow (asteer item 175).

    Built here and started in `main` against the campaign's own engine, before the campaign
    exists. It is not in `build_spec` because it is not part of the spec: AuCaM schedules
    work with a cost, and serving a model for the length of a job has no cost AuCaM could
    charge except its wall -- which is exactly what cancelled the stream at thirty minutes in
    job `25094107`.
    """
    surrogate_cfg = cfg.get("surrogates") or {}
    promotion = _promotion_policy(cfg, args.run_root)
    interval = float(cfg.get("report_interval_s", 30.0))
    return SurrogateService(
        surrogate_models(cfg, args),
        label_store=args.label_store,
        registry_root=promotion.get("registry_root") or str(Path(args.run_root) / "registry"),
        checkpoint_root=args.checkpoints,
        output_dir=args.run_root,
        min_samples=dict(surrogate_cfg.get("min_samples") or {}),
        stream_gpus=int(surrogate_cfg.get("stream_gpus", 0)),
        poll_interval_s=float(surrogate_cfg.get("poll_interval_s", interval)),
        # Per model, because only Model B blocks a cold start. A dict rather than a flag so a
        # campaign enabling it for `pocket_preorg` does not quietly ask for one on
        # `aff_delta`, which `seed_prior_version` would refuse by name at run time.
        seed_prior=dict(surrogate_cfg.get("seed_prior") or {}),
    )


def build_spec(
    cfg: dict[str, Any], args: argparse.Namespace, service: SurrogateService | None = None
) -> CampaignSpec:
    wf = cfg.get("workflows") or {}
    interval = float(cfg.get("report_interval_s", 30.0))
    # ~~rome_cfg~~ -- the `rome:` block sized the training round this campaign no longer
    # runs (backlog 127). The numbers it held now belong to the resident service, which
    # reads them from its own environment ($ASD_MIN_SAMPLES_*, $ASD_TRAIN_GPUS_*).

    def workflow(name: str, block: Any) -> WorkflowConfig:
        own = dict(wf.get(name) or {})
        return WorkflowConfig(
            name=name,
            block=block,
            spending_limit=own.get("spending_limit") or {"cpu_hours": 1.0},
            # AuCaM DROPS a request whose sized limit would fall below this
            # (unfit_dropped), so it is the smallest budget worth starting with
            # — not a minimum grant.  Set it above the learned cost and every
            # launch disappears; left empty there is no floor.
            budget_floor=own.get("budget_floor") or {},
            # Learning off by default: AuCaM sizes a type from the cost of its
            # first few runs, and a design that then costs a little more is
            # cancelled at its own limit.  In a trial that throws away the
            # comparison the promotion depends on, so these three types get the
            # limit the config states, every launch.  Worth turning on per type
            # once its real cost on Delta is known.
            learn=bool(own.get("learn", False)),
            resources=own.get("resources") or {"cpus": 1},
            # ~~A resident workflow has no wall time of its own~~ -- EVERY WORKFLOW THIS
            # CAMPAIGN DECLARES NOW HAS A WALL, because none of them is resident any more
            # (asteer item 175). The sentence this comment used to carry was right and was
            # the whole argument for the change: a bound here would cancel the stream the
            # design chain is scoring against -- and `spending_limit` was that bound by
            # another road, 8 cpus x 0.5 h against a 4.0 cpu_hours limit, which cancelled it
            # at thirty minutes in job `25094107`. A workflow whose wall must not bound it is
            # not a workflow; it is `SurrogateService`.
            max_wall_time_s=own.get("max_wall_time_s"),
            # Per-type concurrency (W1), and NOT `CampaignBudget.max_concurrency_per_workflow`,
            # which caps EVERY type at once. Item 192's own wording named the budget key; that
            # would have serialised `design` too, and design legitimately uses two devices --
            # its two lineages map to GPU 0 and GPU 1, measured in job 25153700's task records.
            # Unset here means the campaign-wide cap still applies, which is the old behaviour.
            max_running=own.get("max_running"),
            # Everything is launched by the controller, with a reason. Nothing is launched at
            # start: the thing that was -- the resident surrogate -- is now started by the
            # driver, before the campaign exists.
            launch_on_start=False,
            # A design or label that stops reporting has stalled; the bound is a
            # multiple of the interval it reports on (AuCaM's own floor is 3x).
            stale_timeout_s=own.get("stale_timeout_s", 4 * interval),
        )

    design = make_design_block(
        args.design_spec,
        args.run_root,
        model=args.model,
        guard=not args.no_guard,
        # How many of a launch's designs get an MD run. A CAP, not a quota: a launch whose
        # Pareto front is smaller labels the whole front (`workflows.select_designs`). It
        # prices a design launch -- k times `md_label`'s measured 0.602-0.793 GPU-h -- against
        # the `label` workflow's own `spending_limit`, so it is campaign config and not a flag.
        top_k=int(cfg.get("design_top_k", DEFAULT_TOP_K)),
        report_interval_s=interval,
    )
    # Stated, never defaulted. The defaults here were `score.input_dir` and
    # `complex_plddt`, and neither matches EITHER label spec -- a default that can only
    # ever be wrong, which is half of why backlog 112 went unnoticed for five days. Both
    # configs state both keys, so requiring them costs nothing.
    for key in ("label_input_param", "score_key"):
        if key not in cfg:
            raise ValueError(
                f"{key!r} is not in the campaign config; it has to name something the "
                "label spec declares, and there is no default that could."
            )
    input_param, score_key = cfg["label_input_param"], cfg["score_key"]
    # OPTIONAL, unlike the two above, and the asymmetry is deliberate: a campaign that does not
    # name a structure key keeps the old behaviour exactly -- the tool resolves the complex from
    # the design directory itself. There is no default that could be wrong here, because the
    # absent case is a real configuration rather than an oversight.
    structure_param = cfg.get("label_structure_param", "")
    # REFUSED HERE, before an engine exists: a stage the label spec does not declare, an
    # objective it does not report, or a spending limit below a declared stage cost. All
    # three used to surface as a per-label warning or a `transient` budget refusal retried
    # to the wall (112). The direction comes back with it, because the spec is where the
    # direction is true and `_judge` compared `got >= bar` for three minimize objectives.
    score_composite = cfg.get("score_composite") or {}
    score_direction = validate_label_wiring(
        args.label_spec,
        input_param=input_param,
        structure_param=structure_param,
        score_key=score_key,
        spending_limit=(wf.get("label") or {}).get("spending_limit"),
        composite=score_composite,
    )
    label = make_label_block(
        args.label_spec,
        args.run_root,
        args.corpus,
        label_store=args.label_store,
        input_param=input_param,
        structure_param=structure_param,
        score_key=score_key,
        composite=score_composite,
        model=args.model,
        guard=not args.no_guard,
        report_interval_s=interval,
    )
    # ~~train = make_train_block(...)~~ -- REMOVED 2026-12-02 by backlog 127. That workflow
    # fine-tuned LigandMPNN, and D1 says this project trains the three surrogates and nothing
    # else: `ligandmpnn` stays a stage called at fixed weights, because an unsteered control arm
    # is only a control if the generator is held still. `make_train_block` is kept in
    # `workflows.py` as the thing a laptop test drives a ROME round with.
    #
    # **THREE SURROGATE WORKFLOWS TAKE ITS PLACE** (option 3, the same day). One resident
    # `rome.Manager` plus its stream per model, over THIS campaign's engine -- which is CON-1,
    # is what `build_surrogates` refusing `flow=None` is about, and is what D3 settled by
    # measurement on 2026-11-19 (jobs `24155998`/`24156746`: three resident streams plus vLLM
    # fit with 28 task slots to spare, so ROME's training here is three workflow TYPES and not
    # one with a model argument).
    # The promotion block is read before the surrogates, because the registry they publish
    # into is the registry the gate reads: one root, named once.
    promotion = _promotion_policy(cfg, args.run_root)
    surrogate_cfg = cfg.get("surrogates") or {}
    chosen = surrogate_models(cfg, args)
    scorer_model = scorer_for(args.design_spec)
    # ~~ONE RESIDENT WORKFLOW PER MODEL~~ -- ONE ROUND WORKFLOW PER MODEL, asteer item 175.
    # A resident workflow is charged the resources it holds times the time it has run, so
    # `resources: {cpus: 8}` against `spending_limit: {cpu_hours: 4.0}` cancelled Model B's
    # stream at exactly thirty minutes in job `25094107` and the six design launches after it
    # all failed. What is declared here now is the thing that HAS a cost: one training round,
    # finite, bounded by `round_timeout_s`, launched when the controller asks. Serving the
    # model between rounds is `build_service` above, which the driver owns.
    rounds = {
        round_workflow(model_id): make_round_block(
            model_id,
            label_store=args.label_store,
            registry_root=promotion.get("registry_root") or str(Path(args.run_root) / "registry"),
            checkpoint_root=args.checkpoints,
            output_dir=args.run_root,
            min_samples=int((surrogate_cfg.get("min_samples") or {}).get(model_id, 20)),
            trainer_gpus=int((surrogate_cfg.get("trainer_gpus") or {}).get(model_id, 1)),
            poll_interval_s=float(surrogate_cfg.get("poll_interval_s", interval)),
            round_timeout_s=float(surrogate_cfg.get("round_timeout_s", 1800.0)),
        )
        for model_id in chosen
    }

    return CampaignSpec(
        name=args.name,
        budget=CampaignBudget(
            capacity=cfg.get("capacity") or {"cpus": 8, "gpus": 1},
            max_concurrent_workflows=int(cfg.get("max_concurrent_workflows", 4)),
            max_concurrency_per_workflow=int(cfg.get("max_concurrency_per_workflow", 1)),
            spending=cfg.get("spending") or {},
        ),
        # The seam, not the bare phase machine: `SteeringController.decide_async` awaits
        # `advise()` and then delegates to `AsdController.decide` unchanged, and since EIII.2
        # its `_judge` promotes through `asteer.registry` instead of handing a design a
        # checkpoint path.  A test pins both.
        controller=SteeringController(
            AsdPolicy(**{**(cfg.get("policy") or {}),
                         "score_direction": score_direction,
                         # The same queue the label workflow writes into. The controller
                         # re-groups it once before each round-asking pass (backlog 143); it
                         # is a CLI argument and not a `policy:` key for the same reason
                         # `make_label_block` takes it as one -- one spelling of the store.
                         "label_store": args.label_store,
                         # The models with a workflow are the models the gate may promote.
                         "surrogates": chosen,
                         # WHAT ENDS THIS CAMPAIGN WHEN ITS SCORER GOES (asteer item 175).
                         # Read off the DESIGN SPEC, because that is where it is true: an arm
                         # whose stages include `preorg_score` cannot finish a round without
                         # Model B, and the control arm and the mock chains declare no such
                         # stage and must never be ended for missing it. Same test
                         # `_await_stream` makes, one layer up.
                         "scorer_model": scorer_model,
                         "scorer_available": service.serving if service is not None else None,
                         **promotion})
        ),
        # FIVE workflow types: design, one label, and one ROUND per surrogate. The
        # architecture of record is six -- `md_label` and `abfe_label` are separate types --
        # and the second labeller is declared the day `abfe_label` does something ([132](#)).
        #
        # ~~`resident=True` for the surrogates~~ -- there is no resident workflow any more
        # (asteer item 175). A round has a wall of its own and must have one: unlike a stream
        # the design chain scores against, a round that never ends is a round nobody should
        # wait for, which is what `round_timeout_s` already said inside the body.
        workflows=[workflow("design", design), workflow("label", label)]
        + [workflow(name, block) for name, block in rounds.items()],
        policy_interval_s=float(cfg.get("policy_interval_s", 5.0)),
        shutdown_timeout_s=float(cfg.get("shutdown_timeout_s", 300.0)),
        checkpoint_dir=args.checkpoint_dir,
    )


async def backends(design_spec: str) -> list[Any] | None:
    """AuCaM's engine gets IMPRESS-A's routes, so one engine serves every workflow.

    `impress_backends` builds `compute` and `local` (and `ai`) from the design
    spec's own backend settings — the same engine a standalone IMPRESS campaign
    would have built for itself.  None when IMPRESS is not installed: AuCaM then
    starts its own local backend and only the fake training path can run.
    """
    try:
        from impress_a.integrations.aucam import impress_backends
    except ImportError as exc:
        log.warning(
            "impress_a not importable (%s) — AuCaM will use its own local "
            "backend; IMPRESS workflows will fail",
            exc,
        )
        return None
    return await impress_backends(design_spec)


async def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--design-spec", required=True, help="IMPRESS-A YAML for one design")
    ap.add_argument("--label-spec", required=True, help="IMPRESS-A YAML for labelling")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--name", default="asd-prototype")
    ap.add_argument("--run-root", default=default_run_root(),
                    help="where IMPRESS runs land; the default carries $SLURM_JOB_ID")
    ap.add_argument("--corpus", default="_asd/corpus", help="records.jsonl lives here")
    # THE STORE THE TRAINER READS, and it is not the corpus above (backlog 127).
    # `records.jsonl` is this campaign's own provenance of labelled designs; the three ROME
    # surrogates read `LabelCorpus(root, model_id)` over an `asteer.labels` queue. Defaults to
    # $ASD_REGISTRY_ROOT's sibling convention -- `run_asd_surrogates_rome.py` reads
    # $ASD_LABEL_ROOT -- so one export makes both sides agree.
    ap.add_argument("--label-store", default=os.environ.get("ASD_LABEL_ROOT", ""),
                    help="asteer.labels queue the ROME surrogates consume ($ASD_LABEL_ROOT)")
    ap.add_argument("--checkpoints", default="_asd/checkpoints")
    ap.add_argument(
        "--checkpoint-dir", default="_asd/aucam_ckpt", help="AuCaM's own checkpoint, for restart"
    )
    # ~~--train-impl~~ -- gone with the training round (backlog 127). `workflows
    # .make_train_block(impl=...)` still takes it; nothing in this campaign calls it.
    ap.add_argument("--surrogates", default="",
                    help="comma-separated model ids to bring up; default all three "
                         "(lig_anchor,pocket_preorg,aff_delta). Two of them have no labels "
                         "until abfe_label exists, so they come up idle -- asteer backlog 132")
    ap.add_argument("--model", default="D", help="IMPRESS-A control model")
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument(
        "--log-file",
        default=None,
        help="also write the log here. Give it a path on a shared filesystem when "
        "running under a launcher that does not pass the head process's stderr "
        "through — Dragon does not, and job 24692415 lost its whole log that way.",
    )
    ap.add_argument(
        "--stack-dump",
        default="",
        help="where `faulthandler` writes its all-thread stacks on SIGUSR1 (backlog 166, 176). "
        "Empty: beside --log-file as <log>.stacks, or stderr when there is no log file. "
        "Give it a path OUTSIDE the run root, so the dumps do not disturb the measurement "
        "that the newest file under the run root is campaign.log itself.",
    )
    ap.add_argument(
        "--stack-dump-interval", type=float, default=None,
        help="seconds between PERIODIC stack dumps. Default none: the dump is armed on "
        "SIGUSR1, which delta_sbatch.sh's watchdog sends when campaign.log stops growing "
        "(backlog 176). Set this only for a run whose PURPOSE is the periodic sampling -- it "
        f"cost job 25094107 -- or export {DUMP_EVERY_ENV}. 0 is the same as the default.")
    args = ap.parse_args(argv)

    # A stream handler AND, when asked, a file handler.
    #
    # Logging writes to stderr, and under `dragon -s` the head process's stderr does
    # not reach the job's error file: job 24534359 (concurrent) wrote 478 lines to
    # `asd_<jobid>.err` and job 24692415 (Dragon), running the same script, wrote 40
    # lines of mpbridge setup and nothing of the campaign's own. The worker count,
    # the policy cycles and the spend lines were all emitted and lost.
    #
    # A redirect in the launcher cannot fix that, because the stream never reaches
    # the launcher to be redirected. Only the process doing the logging can, which
    # is why this is an argument here rather than a `2>` in `delta_sbatch.sh`.
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FORMAT)
    if args.log_file:
        _attach_log_file(args.log_file, level)
        log.info("logging to %s — %s", args.log_file, _describe_log_sinks())

    # IMMEDIATELY AFTER LOGGING AND BEFORE ANYTHING ELSE, because the silence has never been
    # observed to start at a distinguished point and an instrument armed after the backend is
    # built cannot rule out the backend being built. Backlog 166.
    # ALWAYS armed -- there is no longer an off switch, because the thing that is always on is
    # now free: `enable()` fires on a real fault and `register(SIGUSR1)` waits to be asked.
    # Only the PERIODIC dump is optional, and it is the part that cost job 25094107.
    dump_to = args.stack_dump or (f"{args.log_file}.stacks" if args.log_file else "")
    log.info("stack dumps -> %s (backlog 166, 176)",
             arm_stack_dumps(dump_to, args.stack_dump_interval))
    for d in (args.run_root, args.corpus, args.checkpoints):
        Path(d).mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    # The SERVICE first, the spec second: the spec's controller is handed `service.serving`,
    # which is what lets the campaign end rather than spend its wall launching designs that
    # cannot finish (asteer item 175). Built here, started below once there is an engine.
    service = build_service(cfg, args)
    spec = build_spec(cfg, args, service)

    # ROME'S EXAMPLE GOES ON THE PATH **BEFORE** THE BACKEND IS BUILT, AND THE ORDER IS THE
    # WHOLE POINT (asteer item 148). `rome_example_dir` exports `$PYTHONPATH` as well as
    # mutating `sys.path`, because a Dragon worker is a FRESH INTERPRETER that must import
    # `examples.impress.small_molecule_binding.streams` and bare `run_asd_surrogates_rome` in
    # order to UNPICKLE the stream task -- and `sys.path` cannot reach a process that was
    # never forked from this one.
    #
    # But every link of Dragon's chain snapshots `os.environ` AT CREATION: the Batch managers
    # from this process's environ when `Batch()` is constructed, the pool workers from the
    # manager's. `backends(...)` on the next line is where that construction happens, so a
    # `$PYTHONPATH` set after it reaches no worker. The surrogate workflow body calls this too
    # and idempotently, but that body runs long after the backend is up -- which is why job
    # 24988747's stream died at unpickle with `ModuleNotFoundError: No module named
    # 'examples.impress'` while this very process was importing that package happily.
    try:
        rome_example_dir()
    except FileNotFoundError as exc:
        # Not fatal here. A run with no surrogate arm does not need ROME's example, and the
        # surrogate block already refuses by name when it does. Said once, early, because a
        # reader who later watches the stream die deserves to have been warned before it did.
        log.warning("ROME's example is not on the path, so no surrogate stream can start: %s",
                    exc)

    engine_backends = await backends(args.design_spec)

    # The backend is up, so Dragon's own logging setup has run.  Take the log back
    # if it was taken, and say where it is going either way --- the campaign's whole
    # value as evidence depends on this line being true.
    if args.log_file:
        _attach_log_file(args.log_file, level)
    log.info("execution backend(s) ready: %s", _describe_log_sinks())
    for backend in engine_backends or []:
        # asteer row 63: the Dragon pool size is the number this job exists to
        # report, and reading it off the object does not depend on rhapsody's own
        # log line surviving.
        batch = getattr(backend, "batch", None)
        log.info(
            "backend %s: workers=%s",
            type(backend).__name__,
            getattr(batch, "num_workers", "n/a") if batch is not None else "n/a",
        )

    # ONE ENGINE, BUILT HERE, AND IT CANNOT BE TWO (asteer item 175). The service and the
    # campaign share the engine because a backend's task-state callback is a SINGLE SLOT --
    # `rhapsody/backends/base.py:119` assigns `_callback_func`, and the Dragon backend has
    # one too (`execution/dragon.py:459`) -- so a second `WorkflowEngine` over this backend
    # would silently take AuCaM's task events, which is what its charging and telemetry read.
    # AuCaM uses what it is given and leaves it running, exactly as it leaves the backend.
    from radical.asyncflow import WorkflowEngine  # noqa: PLC0415

    flow = await WorkflowEngine.create(backend=engine_backends)
    log.info("engine ready; starting the surrogate service BEFORE the campaign")

    # BEFORE THE CAMPAIGN EXISTS, which is what removes backlog 149's startup race rather
    # than waiting it out: the design client's binding is in place before any design launch
    # can ask for it, so `_await_stream` can now only fail because the service died.
    await service.start(flow)
    poller = asyncio.create_task(service.poll(), name="surrogate-service")
    try:
        cm = CampaignManager(backend=engine_backends, flow=flow)
        outcome = await cm.run(spec)

        log.info(
            "exit=%s promotions=%s spent=%s",
            outcome.exit_reason,
            outcome.summary.get("promotions"),
            outcome.spent,
        )
        log.info("summary: %s", outcome.summary)
    finally:
        # The service outlives the campaign and this is where it stops -- after the campaign,
        # because a label or design still winding down may still score, and before the engine,
        # because its stream tasks run on it.
        poller.cancel()
        with suppress(asyncio.CancelledError):
            await poller
        await service.stop()
        await flow.shutdown(skip_execution_backend=True)
        log.info("surrogate service stopped and the engine shut down")
        # Backlog 176: past here only Dragon's own teardown is left, and a watchdog SIGUSR1
        # arriving in it would walk live frames on a run whose work is already on disk.
        disarm_stack_dumps()
    if engine_backends:
        # AuCaM leaves backends it was given to their owner, and so does the engine above.
        for backend in engine_backends:
            await backend.shutdown()
    return 0 if outcome.goal_reached else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
