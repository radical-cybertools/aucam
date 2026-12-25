#!/usr/bin/env python3
"""
IMPRESS AuCaM campaign — protein-binding design with budget monitoring and live
score reports.

Each AuCaM workflow runs one full IMPRESS-A campaign (design → score → Pareto front).
AuCaM enforces a per-workflow budget (cpu_hours + gpu_hours), cancels overspending
runs, and the ImpressController logs a budget-status line each policy cycle.

Score: `progress` from CampaignDigest — fraction of the requested Pareto front that
is satisfied (0–1; higher is better).  Per-objective bests (complex_plddt,
ligand_iptm, …) travel in metrics and are logged on completion.

Usage
-----
    # Local dev (concurrent backend, all defaults):
    python run_campaign.py --spec path/to/spec.yaml

    # HPC with Dragon and telemetry:
    python run_campaign.py \\
        --spec path/to/spec.yaml \\
        --global-config campaign_configs/global.yaml \\
        --engine dragon --verbose \\
        --telemetry-dir /path/to/tel

Reading order: build_spec → run → main
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import pathlib
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from config import CampaignConfig, GlobalConfig, load_campaign, load_global
from controller import ImpressController, MultiArmController
from quality import QualityController, good_design_reward, objective_bars
from radical.asyncflow import WorkflowEngine
from scheduler import RecordingPolicy, make_policy

from aucam import (
    BanditSchedulingPolicy,
    CampaignBudget,
    CampaignManager,
    CampaignSpec,
    WorkflowConfig,
    format_campaign_summary,
)

# Our own logger, not root's: the IMPRESS path under Dragon reconfigures root
# logging, and root's records go with it (see _setup_logging).
logger = logging.getLogger("impress_campaign")

# ── Campaign spec ──────────────────────────────────────────────────────────────


#: Not a ladder: a 2x2. The two capabilities are switched on independently, so
#: each one's contribution is a difference of arms AND the pair's interaction is
#: measurable -- which a ladder, where every rung also carries the ones below it,
#: cannot give. The arms are `none`, `controller`, `scheduler`, `both`; the
#: capabilities themselves are described at LADDER below.
#:
#: `goal_n` is set unreachably high in every arm rather than switched off: the
#: campaign then ends when the allocation does, which is what "no campaign goal"
#: means. Rules that would divide by "designs still needed" detect this sentinel
#: and switch themselves off (`quality.NO_GOAL_FLOOR`).
NO_GOAL = 10**9

#: Selects the quality experiment, and nothing else.
#:
#: Despite the name, it is not a bar on quality and nothing is scored against
#: it. Success is IMPRESS-A's own `front_satisfying`, read here through
#: `quality.satisfying_designs`, which counts real front members against the
#: spec's own thresholds. The only thing this value does is switch the quality
#: path on by being non-zero.
#:
#: It is emphatically not `quality.front_margin`, which is a composite of
#: per-objective bests taken across DIFFERENT front members: that can clear
#: every bar while no single design satisfies them all, so it tells us only
#: whether a run is still improving.
DEFAULT_QUALITY_BAR = 0.05

#: Two capabilities, and the 2x2 that attributes them.
#:
#: SMART CONTROLLER -- adaptive cancellation. Stops a run that is not going to
#: pay for itself: one whose quality has gone flat, and one that has spent more
#: than `adapt` times what a design costs the campaign's cheapest type.
#: IMPRESS's own `stagnation_limit` is a constant set before the run and only
#: catches a run making NO progress; the second rule needs a view across types
#: that no single run has.
#:
#: SMART SCHEDULER -- adaptive allocation. Chooses which type to launch next by
#: what it returns per gpu-hour, so budget follows the types that pay. IMPRESS
#: launches what it is told to; nothing in one run says another type yields
#: twice as often.
#:
#: `both` is the configuration a user would actually run, and the arm that says
#: whether the two interact or merely add up.
LADDER: dict[str, dict] = {
    "none": dict(
        policy="even",
        prune=False,
        adapt=0.0,
        cost_aware=False,
        goal=False,
        per_wf=True,
        learn=False,
    ),
    "controller": dict(
        policy="even",
        prune=True,
        adapt=1.0,
        cost_aware=False,
        goal=False,
        per_wf=True,
        learn=False,
        finish=True,
    ),
    # The controller as it ships: cancellation alone. `controller` below is
    # this plus the finish rule, which ends runs that are still paying and is
    # off by default because it loses designs.
    "cancel": dict(
        policy="even",
        prune=True,
        adapt=1.0,
        cost_aware=False,
        goal=False,
        per_wf=True,
        learn=False,
        finish=False,
    ),
    "scheduler": dict(
        policy="bandit",
        prune=False,
        adapt=0.0,
        cost_aware=True,
        goal=False,
        per_wf=True,
        learn=False,
    ),
    # Cancellation without truncation, steered. In `both` the bandit does
    # reallocate the freed budget toward high_yield, but the finish rule cuts
    # those runs short, so each one is worth fewer designs than it would have
    # been. This arm frees budget the same way without devaluing what the
    # budget then buys. (Figures move with the polling interval; the README
    # carries them, deliberately not this comment.)
    "both_cancel": dict(
        policy="bandit",
        prune=True,
        adapt=1.0,
        cost_aware=True,
        goal=False,
        per_wf=True,
        learn=False,
        finish=False,
    ),
    "both": dict(
        policy="bandit",
        prune=True,
        adapt=1.0,
        cost_aware=True,
        goal=False,
        per_wf=True,
        learn=False,
        finish=True,
    ),
}
#: `learn` is off everywhere: no arm varies allocation sizing, so the cost
#: model only records.
for _r in LADDER.values():
    _r.setdefault("adapt", 0.0)
for _rung in LADDER.values():
    _rung.setdefault("learn", False)


def _seeded_specs(specs_dir: str, wf_specs: dict[str, str], seed: int) -> str:
    """Copies of the arms' specs with `seed` set, in a temp dir.

    The mock tools take a seed -- "per-lineage draw; replicas are only
    independent if this is honoured" -- and default it to null, which is why
    every repeat of a campaign returned identical numbers.  Setting it per
    repeat is what makes repeats mean anything, and it changes no behaviour
    IMPRESS does not already have: nothing here edits the IMPRESS checkout.
    """
    import yaml

    out = pathlib.Path(tempfile.mkdtemp(prefix=f"impress_seed{seed}_"))
    for wf_type, filename in wf_specs.items():
        spec = yaml.safe_load((pathlib.Path(specs_dir) / filename).read_text())
        params = spec.setdefault("params", {})
        # One draw per tool per arm: the same seed everywhere would correlate
        # the arms, which is the opposite of what a repeat is for.
        for offset, tool in enumerate(sorted(params)):
            if isinstance(params[tool], dict):
                params[tool]["seed"] = (seed * 1000 + offset * 17) % 2147483647
        spec["campaign_id"] = f"{spec.get('campaign_id', wf_type)}-s{seed}"
        (out / filename).write_text(yaml.safe_dump(spec, sort_keys=False))
    return str(out)


def build_spec(
    *,
    name: str,
    spec_path: str,
    ccfg: CampaignConfig,
    scheduling_policy=None,
    model: str = "D",
    report_interval_s: float = 30.0,
    guard: bool = True,
    summary_path: str | None = None,
) -> CampaignSpec:
    """Describe one IMPRESS campaign: one workflow type, budget, and controller.

    Uses `impress_a.integrations.aucam.workflow_config()` so that the spending
    limit and resource numbers come from the IMPRESS offer (the same numbers the
    IMPRESS campaign enforces internally), keeping them consistent.
    """
    try:
        from impress_a.integrations.aucam import reward_fn as impress_reward_fn
        from impress_a.integrations.aucam import workflow_config as impress_workflow_config

        wf_config_kwargs = impress_workflow_config(
            spec_path,
            name="impress",
            model=model,
            report_interval_s=report_interval_s,
            guard=guard,
        )
        wf_config = wf_config_kwargs  # already a WorkflowConfig
        reward_fn = impress_reward_fn
    except ImportError:
        # IMPRESS not installed: fall back to manual config (useful for testing)
        logger.warning(
            "impress_a not importable — falling back to manually configured WorkflowConfig. "
            "Install IMPRESS-A (`pip install -e /path/to/IMPRESS/agent`) for full integration."
        )
        from impress_a.integrations.aucam import make_impress_worker  # will also raise if absent

        wf_config = WorkflowConfig(
            name="impress",
            workflow=make_impress_worker(
                spec_path, model=model, guard=guard, report_interval_s=report_interval_s
            ),
            stale_timeout_s=ccfg.workflows.impress.stale_timeout_s,
            launch_on_start=True,
            spending_limit=ccfg.workflows.impress.spending_limit,
            resources=ccfg.workflows.impress.resources,
            cost_rate=_derived_cost_rate(ccfg.workflows.impress.resources),
        )
        reward_fn = None

    ctrl = ImpressController(
        goal_n=ccfg.controller.goal_n,
        score_floor=ccfg.workflows.impress.score_floor,
        budget_warn_fraction=ccfg.controller.budget_warn_fraction,
    )

    # Bandit with IMPRESS-aware reward (progress fraction) when available,
    # else default throughput reward.
    if scheduling_policy is None:
        policy_kwargs = {}
        if reward_fn is not None:
            policy_kwargs["reward_fn"] = reward_fn
        scheduling_policy = BanditSchedulingPolicy(**policy_kwargs)

    spending: dict[str, float] = {}
    for dim in ("cpu_hours", "gpu_hours"):
        v = ccfg.budget.spending.get(dim)
        if v is not None:
            spending[dim] = v

    return CampaignSpec(
        name=name,
        budget=CampaignBudget(
            max_concurrent_workflows=ccfg.budget.max_concurrent,
            max_concurrency_per_workflow=ccfg.budget.max_concurrency_per_workflow,
            capacity=ccfg.budget.capacity,
            spending=spending if spending else {},
        ),
        controller=ctrl,
        workflows=[wf_config],
        policy_interval_s=ccfg.policy_interval_s,
        shutdown_timeout_s=ccfg.shutdown_timeout_s,
        summary_path=summary_path,
        checkpoint_dir=ccfg.checkpoint_dir,
        max_consecutive_failures=ccfg.max_consecutive_failures,
        scheduling_policy=scheduling_policy,
    )


# ── Execution ──────────────────────────────────────────────────────────────────


def _spending_for(budget) -> dict[str, float]:
    """The campaign's spending limit: what the config states, or the allocation.

    With `wall_hours` set, the allocation is the budget: each resource's hours
    are capacity x wall_hours, so a job's own size decides what the campaign
    may spend.  AuCaM has no wall_hours of its own -- it keeps spending
    dimensions and `max_wall_time_s` -- so the arithmetic belongs here.  A
    dimension the config states caps that one tighter and wins.
    """
    stated = {
        dim: float(v) for dim in ("cpu_hours", "gpu_hours") if (v := budget.spending.get(dim))
    }
    if not budget.wall_hours:
        return stated
    derived = {
        hours: float(budget.capacity.get(res, 0)) * float(budget.wall_hours)
        for res, hours in (("cpus", "cpu_hours"), ("gpus", "gpu_hours"))
        if budget.capacity.get(res)
    }
    derived.update(stated)
    return derived


# ── Three workflow types ───────────────────────────────────────────────────────

#: The three workflow types, by what a campaign gets back from them.
#:
#: They are not "fast / medium / slow": measured against the chain, difficulty
#: separates a target that YIELDS from one that does not, far more sharply than
#: it separates how long yielding takes. With a finite `target_front` a run
#: that is going to succeed stops at about 4 cycles, and one that is not is
#: stopped by IMPRESS's own `stagnation_limit` at about the same point.
#:
#:   high_yield   clears its bars and stops, ~4 cycles
#:   marginal     clears sometimes; the type the scheduler has to weigh
#:   dead_end     never clears; IMPRESS gives up on each run by itself
_WF_SPECS = {
    "high_yield": "mock-yield-high.yaml",
    "marginal": "mock-yield-marginal.yaml",
    "dead_end": "mock-yield-dead.yaml",
}
_QUALITY_SPECS = _WF_SPECS


def build_multi_arm_spec(
    *,
    name: str,
    specs_dir: str,
    ccfg: CampaignConfig,
    model: str = "D",
    report_interval_s: float = 1.0,
    guard: bool = True,
    telemetry_path: str | None = None,
    policy_name: str = "bandit",
    score_floor: float = 0.0,
    cost_cancel: float = 0.0,
    quality_bar: float = 0.0,
    stops: bool = True,
    finish_on_deliver: bool = False,
    cost_aware: bool | None = None,
    per_wf_budget: bool = True,
    learn: bool = False,
    adapt: float = 0.0,
    wf_gpu_limit: float | None = None,
    no_design: float = 0.018,
    patience: float = 0.018,
    summary_path: str | None = None,
) -> CampaignSpec:
    """Three IMPRESS workflow types (tractable / borderline / refractory).

    Each is a separate WorkflowConfig backed by its own IMPRESS spec. The
    scheduling policy learns rewards from the progress scores they report and
    shifts allocation toward the types that pay — which is why it calls them
    arms.

    With `quality_bar` set this is experiment 2: the types' quality specs, a
    QualityController deciding how long each run lives, and a cost-aware bandit
    rewarded for good designs.
    """
    from impress_a.integrations.aucam import reward_fn as impress_reward_fn
    from impress_a.integrations.aucam import workflow_config as impress_workflow_config

    # What the campaign may spend in total.  The baseline gets the whole of it
    # per workflow: "no per-workflow budget" means a run may spend the
    # allocation if its own convergence needs it, not that it inherits the
    # spec's 4.0 ceiling -- which exceeds the allocation, so AuCaM would
    # refuse to start it at all.
    campaign_spending = _spending_for(ccfg.budget)
    specs_path = Path(specs_dir)
    wf_specs = _QUALITY_SPECS if quality_bar else _WF_SPECS
    wf_configs = []
    for wf_type, spec_file in wf_specs.items():
        type_cfg = getattr(ccfg.workflows, wf_type, None)
        overrides: dict = {}
        if not per_wf_budget:
            overrides["spending_limit"] = dict(campaign_spending)
        elif type_cfg is not None:
            # A small per-launch reservation (0.5 gpu_hours) instead of the spec's own
            # 4.0 ceiling, so all three types fit in the campaign budget at once.
            if gpu_sl := type_cfg.spending_limit.get("gpu_hours"):
                overrides["spending_limit"] = {"gpu_hours": float(gpu_sl)}
            if type_cfg.budget_floor:
                overrides["budget_floor"] = dict(type_cfg.budget_floor)
            overrides["stale_timeout_s"] = type_cfg.stale_timeout_s
        # Cost learning off: each type's cycle count is fixed, so a learned cost would
        # only narrow the limit until launches were dropped for being under the floor.
        # Cost learning: AuCaM learns what a type actually costs and sizes its
        # limit from that, instead of every type sharing one fixed figure.
        # This is "give more budget to the workflows that pay", and it is the
        # top rung's capability -- off everywhere below it.
        overrides["learn"] = learn
        if wf_gpu_limit:
            overrides["spending_limit"] = {"gpu_hours": float(wf_gpu_limit)}
        wf_configs.append(
            impress_workflow_config(
                specs_path / spec_file,
                name=wf_type,
                model=model,
                report_interval_s=report_interval_s,
                guard=guard,
                **overrides,
            )
        )

    if quality_bar:
        bars = objective_bars(specs_path / next(iter(wf_specs.values())))
        ctrl = QualityController(
            workflow_types=list(wf_specs),
            bars=bars,
            quality_bar=quality_bar,
            goal_n=ccfg.controller.goal_n,
            no_design=no_design,
            patience=patience,
            stops=stops,
            finish_on_deliver=finish_on_deliver,
            adapt=adapt,
            telemetry_path=telemetry_path,
            in_flight_per_type=ccfg.budget.max_concurrency_per_workflow,
            budget_warn_fraction=ccfg.controller.budget_warn_fraction,
        )
        reward_fn = good_design_reward()
        # Set by the ladder: `steer` ranks types by reward, `budget` by reward
        # per gpu-hour.  Falling back to True keeps the pre-ladder behaviour.
        cost_aware = True if cost_aware is None else cost_aware
    else:
        ctrl = MultiArmController(
            workflow_types=list(wf_specs),
            goal_n=ccfg.controller.goal_n,
            budget_warn_fraction=ccfg.controller.budget_warn_fraction,
            telemetry_path=telemetry_path,
            in_flight_per_type=ccfg.budget.max_concurrency_per_workflow,
            score_floor=score_floor,
            cost_cancel={"gpu_hours": cost_cancel} if cost_cancel else None,
        )
        reward_fn = impress_reward_fn
        cost_aware = False if cost_aware is None else cost_aware

    spending = _spending_for(ccfg.budget)

    budget = ccfg.budget
    return CampaignSpec(
        name=name,
        budget=CampaignBudget(
            max_concurrent_workflows=budget.max_concurrent,
            max_concurrency_per_workflow=budget.max_concurrency_per_workflow,
            capacity=budget.capacity,
            # _spending_for: the config's figures, or capacity x wall_hours.
            spending=spending,
            on_limit=budget.on_limit,
            max_waiting_tasks=budget.max_waiting_tasks,
        ),
        controller=ctrl,
        workflows=wf_configs,
        policy_interval_s=ccfg.policy_interval_s,
        shutdown_timeout_s=ccfg.shutdown_timeout_s,
        checkpoint_dir=ccfg.checkpoint_dir,
        summary_path=summary_path,
        # Wrapped so the figures can show WHICH type the scheduler picked and when —
        # the launch order and the exploration behind it live only in the scheduler.
        # The baseline policies are wrapped too, or an A/B would compare a recorded
        # run against an empty one.
        scheduling_policy=RecordingPolicy(
            make_policy(policy_name, reward_fn=reward_fn, cost_aware=cost_aware),
            ctrl.record,
        ),
    )


def _resolve_spec(spec: str) -> str:
    """A path to a spec file, or the name of one impress_a ships.

    The specs live in the IMPRESS checkout, so a path to one is long and
    machine-dependent; a bare `mock-yield-high.yaml` is what a reader
    can type.
    """
    if Path(spec).is_file():
        return spec
    candidate = Path(_impress_specs_dir()) / Path(spec).name
    if candidate.is_file():
        return str(candidate)
    raise SystemExit(
        f"no spec at {spec!r}, and IMPRESS has none by that name. "
        f"It has: {', '.join(sorted(f.name for f in Path(_impress_specs_dir()).glob('*.yaml')))}"
    )


def _impress_specs_dir() -> str:
    """Where the specs live: `./specs`, else `agent/campaigns/` in IMPRESS.

    The experiments' three difficulty arms are not IMPRESS's own specs, and
    are not kept here either: `make_specs.py` derives them from IMPRESS's mock
    spec into `./specs`, which is what this prefers.  Failing that, the
    IMPRESS checkout -- `--specs-dir` (handled by the caller), `$IMPRESS_DIR`,
    then the checkout behind an editable `impress_a` install -- since the
    single-type specs do live there.
    """
    local = Path(__file__).parent / "specs"
    if local.is_dir():
        return str(local)
    if impress_dir := os.environ.get("IMPRESS_DIR"):
        path = Path(impress_dir) / "agent" / "campaigns"
    else:
        import impress_a  # noqa: PLC0415 - only to locate an editable checkout

        # <checkout>/agent/src/impress_a/__init__.py -> <checkout>/agent/campaigns
        path = Path(impress_a.__file__).resolve().parents[2] / "campaigns"
    if not path.is_dir():
        raise SystemExit(
            f"no IMPRESS specs at {path}.\n"
            "Set IMPRESS_DIR to your IMPRESS checkout, or point --specs-dir at a "
            "directory holding " + ", ".join(_WF_SPECS.values())
        )
    return str(path)


def _check_specs(specs_dir: str, wf_specs: dict[str, str]) -> None:
    """Stop now if a spec is missing, naming every one of them.

    Without this the campaign fails inside the first workflow_config() call,
    after the engine is up, with one file named -- and an experiment script
    then runs three more campaigns that fail the same way.
    """
    missing = [f for f in wf_specs.values() if not (Path(specs_dir) / f).is_file()]
    if not missing:
        return
    have = sorted(p.name for p in Path(specs_dir).glob("*.y*ml"))
    raise SystemExit(
        f"{specs_dir}: no " + ", ".join(missing) + ".\n"
        "These are the experiment's three difficulty arms. Write them with\n"
        "    python make_specs.py\n"
        "which derives them from IMPRESS's own mock spec (it needs IMPRESS_DIR or\n"
        "--from), or point --specs-dir at a directory that already holds them."
        + (f"\nWhat is in that directory: {', '.join(have)}" if have else "")
    )


async def _make_backends(gcfg: GlobalConfig, spec_path: str):
    """The execution backend(s) to build AuCaM's engine over.

    IMPRESS-A runs its tasks on AuCaM's engine and routes them by name, so the
    engine needs IMPRESS's `compute` and `local` routes (plus `ai` for a locally
    hosted reasoner): `impress_backends()` builds them from the IMPRESS spec's
    `backend` and `backend_config`, and returns a list that AsyncFlow (>= 0.7)
    takes as named routes.  Without it (an IMPRESS-A older than CON-1), one
    backend chosen by `engine`, as before.
    """
    try:
        from impress_a.integrations.aucam import impress_backends
    except ImportError:
        impress_backends = None
    if impress_backends is not None:
        backends = await impress_backends(spec_path)
        logger.info(
            "Execution backends from the IMPRESS spec (its `backend` setting; "
            "--engine=%s only picks the launcher): %s",
            gcfg.engine,
            ", ".join(getattr(b, "name", type(b).__name__) for b in backends),
        )
        return backends
    if gcfg.engine == "dragon":
        from rhapsody.backends.execution.dragon import DragonExecutionBackend

        return await DragonExecutionBackend()
    from rhapsody.backends.execution.concurrent import ConcurrentExecutionBackend

    return await ConcurrentExecutionBackend()


async def run(
    gcfg: GlobalConfig,
    ccfg: CampaignConfig,
    spec_path: str,
    args: argparse.Namespace,
) -> None:
    if args.multi_arm:
        import tempfile  # noqa: PLC0415 - only for a multi-arm run

        # A fresh provenance root per run: otherwise IMPRESS reloads the
        # previous run's results.jsonl, finds the objectives already
        # satisfied, and stops.
        #
        # An IMPRESS_A_RUN_ROOT already in the environment is honoured, so a
        # single campaign's provenance can be kept and audited -- the campaign's
        # design count checked against IMPRESS's own record rather than against
        # AuCaM's view of it. Use it for ONE run at a time: reusing a populated
        # root across runs is the failure the paragraph above describes.
        if not os.environ.get("IMPRESS_A_RUN_ROOT"):
            os.environ["IMPRESS_A_RUN_ROOT"] = tempfile.mkdtemp(prefix="impress_multi_arm_")
        logger.info("[PROVENANCE] IMPRESS run root: %s", os.environ["IMPRESS_A_RUN_ROOT"])
        specs_dir = args.specs_dir or _impress_specs_dir()
        # The rung decides the switches; it is applied before anything reads
        # them, so --ladder and a stray --policy cannot disagree.
        rung = LADDER[args.ladder] if args.ladder else None
        if rung:
            args.policy = rung["policy"]
            # EVERY rung runs the same specs and scores designs the same way.
            # Only whether the controller ACTS on that score changes.  Picking
            # specs by `--quality-bar`, as the pre-ladder code did, gave the
            # lower rungs the stop-at-first-clear specs and the upper rungs the
            # keep-improving ones, so the arms were not the same experiment and
            # the comparison was meaningless.
            args.quality_bar = args.quality_bar or DEFAULT_QUALITY_BAR
            args.no_stops = not rung["prune"]
            if args.budget_gpu_hours:
                # The allocation, identical for every arm.  It is what stops
                # the baseline, which has no campaign goal of its own.
                ccfg.budget.spending["gpu_hours"] = args.budget_gpu_hours
            if not rung["goal"]:
                # The CONTROLLER reads ccfg.controller.goal_n, and main() has
                # already copied args.goal_n into it by the time we get here.
                # Setting args.goal_n alone silently did nothing, which made
                # `none` run with the sweep's --goal-n and come out identical
                # to `goal`.
                ccfg.controller.goal_n = NO_GOAL
                args.goal_n = NO_GOAL
        wf_specs = _QUALITY_SPECS if (rung or args.quality_bar) else _WF_SPECS
        _check_specs(specs_dir, wf_specs)
        if args.seed is not None:
            specs_dir = _seeded_specs(specs_dir, wf_specs, args.seed)
            logger.info("[SEED] %d: specs in %s", args.seed, specs_dir)
        # All three types use the same backend; build routes from any spec.
        spec_path = str(Path(specs_dir) / next(iter(wf_specs.values())))
        name = "impress-multi-arm"
        spec = build_multi_arm_spec(
            name=name,
            specs_dir=specs_dir,
            ccfg=ccfg,
            model=args.model,
            report_interval_s=args.report_interval_s,
            guard=not args.no_guard,
            telemetry_path=args.telemetry_out,
            policy_name=args.policy,
            score_floor=args.score_floor,
            cost_cancel=args.cost_cancel,
            quality_bar=args.quality_bar,
            stops=not args.no_stops,
            finish_on_deliver=(rung.get("finish", False) if rung else args.finish),
            cost_aware=rung["cost_aware"] if rung else None,
            per_wf_budget=rung["per_wf"] if rung else True,
            learn=rung["learn"] if rung else False,
            adapt=(args.adapt_k if args.adapt_k is not None else (rung["adapt"] if rung else 0.0)),
            wf_gpu_limit=args.wf_gpu_limit,
            no_design=args.no_design,
            patience=args.patience,
            summary_path=(args.summary or None),
        )
    else:
        spec_path = _resolve_spec(spec_path)
        name = f"impress-{Path(spec_path).stem}"
        spec = build_spec(
            name=name,
            spec_path=spec_path,
            ccfg=ccfg,
            model=args.model,
            report_interval_s=args.report_interval_s,
            guard=not args.no_guard,
            summary_path=(args.summary or None),
        )

    flow = await WorkflowEngine.create(backend=await _make_backends(gcfg, spec_path))

    cm = CampaignManager(
        flow,
        enable_telemetry=gcfg.telemetry.enabled,
        telemetry_checkpoint_dir=gcfg.telemetry.dir or None,
    )

    started = time.monotonic()
    try:
        outcome = await cm.run(spec)
    finally:
        await flow.shutdown()  # and with it every backend
    _log_outcome(outcome)
    if getattr(args, "results_out", None):
        _write_results(
            args.results_out,
            rung=getattr(args, "ladder", None),
            outcome=outcome,
            elapsed=time.monotonic() - started,
        )


def _log_outcome(outcome) -> None:
    """Log the campaign summary: the same text AuCaM writes to --summary.

    One renderer for both, so the console and the file cannot drift apart.
    The IMPRESS scores come through as the controller's summary, which
    `ImpressController.get_summary` fills.
    """
    logger.info("")
    for line in format_campaign_summary(outcome).rstrip("\n").split("\n"):
        logger.info(line)


def _write_results(path: str, *, rung: str | None, outcome, elapsed: float) -> None:
    """One run, as the few numbers the staircase is drawn from.

    `--summary` is prose for a human; this is the record `plot_results.py`
    reads.  Everything here comes off the outcome AuCaM returns -- nothing is
    recomputed, so the file cannot disagree with the console.
    """
    # `summary` is CampaignOutcome's field for the controller's own aggregates
    # (quality.QualityController.get_summary); completed/cancelled/failed are
    # per workflow_type counts.
    ctrl = dict(getattr(outcome, "summary", {}) or {})
    spent = dict(getattr(outcome, "spent", {}) or {})
    completed = dict(getattr(outcome, "completed", {}) or {})
    cancelled = dict(getattr(outcome, "cancelled", {}) or {})
    failed = dict(getattr(outcome, "failed", {}) or {})
    best = [
        v.get("best_progress")
        for v in ctrl.values()
        if isinstance(v, dict) and v.get("best_progress") is not None
    ]
    record = {
        "rung": rung,
        "exit": str(getattr(outcome, "exit_reason", "")),
        "goal_reached": bool(getattr(outcome, "goal_reached", False)),
        "elapsed_s": round(getattr(outcome, "elapsed_s", None) or elapsed, 2),
        "spent": spent,
        "gpu_hours": spent.get("gpu_hours"),
        "cpu_hours": spent.get("cpu_hours"),
        "completed": completed,
        "cancelled": cancelled,
        "failed": failed,
        "workflows": sum(completed.values()) + sum(cancelled.values()) + sum(failed.values()),
        # The campaign's product: DESIGNS that satisfied every bounded objective
        # (IMPRESS's own `front_satisfying`), summed over the runs -- not runs
        # that produced one, which undercounted every run that returned several.
        "good_designs": sum(v.get("n", 0) for v in ctrl.values() if isinstance(v, dict)),
        # A composite of the front's per-objective bests, which may belong to
        # different designs (quality.front_margin). Reported for colour; it is
        # NOT evidence that a design exists, and nothing is scored on it.
        "best_front_margin": max(best) if best else None,
        "by_type": ctrl,
    }
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_text(json.dumps(record, indent=1, default=str))
    logger.info("[RESULTS] wrote %s", path)


def _setup_logging(level: int, aucam_log: str | None = None) -> None:
    """Send every log line to stderr, and keep it there.

    stderr is what Slurm writes to the job's output file (delta_sbatch.sh asks
    for one file, so stdout and stderr land together).  The catch is that the
    IMPRESS path under Dragon calls ``logging.basicConfig(force=True)`` of its
    own, which closes root's handlers and takes AuCaM's lines and ours with
    them -- the run then ends with no record of what the campaign did.  A
    handler on a named logger is not root's to close, so these three keep
    their own and stop propagating; root is still configured for everyone
    else (asyncflow, rhapsody), and loses nothing of ours when it is reset.
    """
    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-7s  %(name)-30s  %(message)s", datefmt="%H:%M:%S"
    )
    # --aucam-log: this campaign's own story, without IMPRESS's or AsyncFlow's
    # lines, which a long run buries it under.  The experiment scripts keep one
    # per run beside the telemetry.
    log_file = None
    if aucam_log:
        Path(aucam_log).parent.mkdir(parents=True, exist_ok=True)
        log_file = logging.FileHandler(aucam_log, mode="w")
        log_file.setFormatter(fmt)
    root = logging.StreamHandler(sys.stderr)
    root.setFormatter(fmt)
    logging.basicConfig(level=level, handlers=[root], force=True)

    for name in ("aucam", "impress_a", "impress_campaign", "controller", "quality", "scheduler"):
        own = logging.getLogger(name)
        own.setLevel(level)
        if not own.handlers:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(fmt)
            own.addHandler(handler)
        if log_file is not None:
            own.addHandler(log_file)
        own.propagate = False  # it has its own handler: root would duplicate it


def _build_parser(gcfg: GlobalConfig, ccfg: CampaignConfig) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="IMPRESS AuCaM campaign",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--spec",
        help="one workflow type: a spec file, or the name of one impress_a ships",
    )
    mode.add_argument(
        "--multi-arm",
        action="store_true",
        default=False,
        help="three workflow types steered by the policy: tractable / borderline / refractory",
    )
    p.add_argument(
        "--specs-dir",
        default=None,
        help="directory holding the mock-yield-*.yaml specs "
        "(default: $IMPRESS_DIR/agent/campaigns)",
    )
    p.add_argument(
        "--telemetry-out",
        default=None,
        help="write per-event telemetry JSON here (--multi-arm; read by plot_results.py)",
    )
    p.add_argument(
        "--aucam-log",
        default=None,
        help="also write AuCaM's and this campaign's log lines, without IMPRESS's "
        "or AsyncFlow's, to this file",
    )
    p.add_argument(
        "--summary",
        default=ccfg.summary_path,
        help="where to write the campaign summary: a directory, a file, or '' to skip "
        "(a log line can be lost; the file cannot)",
    )
    p.add_argument("--global-config", default=None)
    p.add_argument("--campaign-config", default=None)
    p.add_argument("-v", "--verbose", action="store_true", default=gcfg.verbose)
    p.add_argument("--engine", choices=["default", "concurrent", "dragon"], default=gcfg.engine)
    p.add_argument(
        "--telemetry-dir", default=gcfg.telemetry.dir, help="enables telemetry JSONL output"
    )
    p.add_argument("--model", default="D", help="IMPRESS policy model letter (D, B, …)")
    p.add_argument(
        "--no-guard",
        action="store_true",
        default=False,
        help="disable IMPRESS gate guards (for testing)",
    )
    p.add_argument(
        "--report-interval-s",
        type=float,
        default=None,
        help="how often each IMPRESS workflow reports to AuCaM, seconds "
        "(default 30.0; 1.0 with --multi-arm and 0.05 with --quality-bar, "
        "so every cycle is seen)",
    )

    # Controller
    p.add_argument(
        "--adapt-k",
        type=float,
        default=None,
        help="cancel a run once it has spent this multiple of what a design costs "
        "the campaign's cheapest type (overrides the rung's own value)",
    )
    p.add_argument(
        "--wf-gpu-limit",
        type=float,
        default=None,
        help="per-workflow gpu_hours limit, for every type. The config ships 0.5 "
        "against a typical run cost of 0.06, so it never binds and no "
        "allocation decision has a consequence; set it near the cliff",
    )
    p.add_argument(
        "--budget-gpu-hours",
        type=float,
        default=None,
        help="the allocation every arm gets. The baseline has no campaign goal, "
        "so this is the only thing that stops it",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="pin the mock's draws to this seed. WARNING: it writes one seed into "
        "every workflow's spec, which overrides the per-workflow replica seed "
        "and makes every instance of a type identical -- `marginal` then "
        "yields 100%% or 0%% and never in between. Leave it off for an "
        "experiment; use it only to reproduce one exact campaign",
    )
    p.add_argument(
        "--results-out",
        default=None,
        help="write this run's numbers as JSON, for plot_results.py",
    )
    p.add_argument(
        "--ladder",
        choices=list(LADDER),
        default=None,
        help="one arm of the 2x2 (--multi-arm): none, controller, scheduler, both. "
        "Sets --policy/--quality-bar/--goal-n together and overrides them, so "
        "an arm cannot be half-configured",
    )
    p.add_argument(
        "--goal-n",
        type=int,
        default=ccfg.controller.goal_n,
        help="completions before campaign terminates",
    )
    p.add_argument(
        "--score-floor",
        type=float,
        default=ccfg.workflows.impress.score_floor,
        help="cancel mid-run if progress drops below this (0 = disable)",
    )
    p.add_argument("--max-concurrent", type=int, default=ccfg.budget.max_concurrent)
    p.add_argument("--checkpoint-dir", default=ccfg.checkpoint_dir)
    p.add_argument(
        "--policy",
        choices=["bandit", "throughput", "fifo", "even"],
        default=getattr(gcfg.scheduling, "policy", "bandit"),
        help="how the queue is ordered and sized (--multi-arm; see scheduler.py)",
    )
    p.add_argument(
        "--policy-interval-s",
        type=float,
        default=None,
        help="seconds between controller decisions (default from campaign.yaml; "
        "0.1 with --quality-bar, so a run is stopped within a cycle)",
    )
    p.add_argument(
        "--cost-cancel",
        type=float,
        default=0.0,
        help="cancel a run that spends this many gpu_hours without improving",
    )

    # Experiment 2: N good designs for the fewest GPU-hours
    p.add_argument(
        "--quality-bar",
        type=float,
        default=0.0,
        help="experiment 2 (--multi-arm): count designs whose quality reaches this bar "
        "(0-1; 0 = experiment 1)",
    )
    p.add_argument(
        "--finish",
        action="store_true",
        default=False,
        help="end a run as soon as it delivers a design. Off by default: it "
        "forfeits the run's near-free later designs and costs about 2 "
        "designs per campaign (the `controller` and `both` arms set it)",
    )
    p.add_argument(
        "--no-stops",
        action="store_true",
        default=False,
        help="experiment 2 baseline: the controller never stops a run",
    )
    p.add_argument(
        "--no-design",
        type=float,
        default=0.018,
        help="experiment 2: stop a run with no design after this many gpu_hours",
    )
    p.add_argument(
        "--patience",
        type=float,
        default=0.018,
        help="experiment 2: stop a run that has not improved for this many gpu_hours",
    )

    # Budget overrides
    p.add_argument(
        "--wall-hours",
        type=float,
        default=ccfg.budget.wall_hours,
        help="the allocation's wall time: the budget becomes capacity x wall_hours",
    )
    p.add_argument(
        "--on-limit",
        choices=["cancel", "finish"],
        default=ccfg.budget.on_limit,
        help="at the spending limit: cancel running workflows, or let them finish",
    )
    p.add_argument(
        "--spending-cpu-hours",
        type=float,
        default=None,
        help="campaign-wide CPU-hour spending limit",
    )
    p.add_argument(
        "--spending-gpu-hours",
        type=float,
        default=None,
        help="campaign-wide GPU-hour spending limit",
    )
    return p


def _derived_cost_rate(resources: dict) -> dict:
    """The charge rate AuCaM used to derive from `resources` itself.

    AuCaM charges a workflow that reports nothing at cost_rate x run time.  It
    used to derive that rate from `resources` (cpus -> cpu_hours); stating it
    here keeps the charge identical and survives `resources` going away.
    """
    rate = {}
    for res, dim in (("cpus", "cpu_hours"), ("gpus", "gpu_hours")):
        if float(resources.get(res, 0) or 0) > 0:
            rate[dim] = float(resources[res])
    return rate


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--global-config")
    pre.add_argument("--campaign-config")
    pre_args, _ = pre.parse_known_args()
    # A config named on the command line must exist.  Falling back to the
    # built-in defaults (8 CPUs, 2 GPUs, no budget) once ran a Dragon job whose
    # IMPRESS run never fit and ended in seconds, without saying why.
    for opt, given in (
        ("--global-config", pre_args.global_config),
        ("--campaign-config", pre_args.campaign_config),
    ):
        if given is not None and not Path(given).exists():
            sys.exit(f"run_campaign.py: {opt} {given}: no such file")
    pre_args.global_config = pre_args.global_config or "campaign_configs/global.yaml"
    pre_args.campaign_config = pre_args.campaign_config or "campaign_configs/campaign.yaml"

    gcfg = (
        load_global(pre_args.global_config)
        if Path(pre_args.global_config).exists()
        else GlobalConfig()
    )
    ccfg = (
        load_campaign(pre_args.campaign_config)
        if Path(pre_args.campaign_config).exists()
        else CampaignConfig()
    )

    args = _build_parser(gcfg, ccfg).parse_args()

    gcfg.engine = args.engine if args.engine != "default" else gcfg.engine
    gcfg.verbose = args.verbose
    gcfg.telemetry.dir = args.telemetry_dir
    if args.telemetry_dir:
        gcfg.telemetry.enabled = True

    quality = args.multi_arm and args.quality_bar > 0
    if args.report_interval_s is None:
        # A quality run is steered per cycle, so it has to be seen per cycle.
        args.report_interval_s = 0.05 if quality else 1.0 if args.multi_arm else 30.0
    if args.policy_interval_s is not None:
        ccfg.policy_interval_s = args.policy_interval_s
    elif quality:
        ccfg.policy_interval_s = 0.1

    # The mock's run-to-run spread is an ENVIRONMENT variable, so a campaign run
    # directly (rather than through run_experiments.sh, which exports it) uses
    # the default of 1.0 -- where `marginal` never clears and the three types
    # collapse to a step function. The run still succeeds and reports plausible
    # numbers, which is what makes it worth a warning.
    if args.multi_arm:
        _spread = os.environ.get("IMPRESS_A_MOCK_SPREAD")
        if _spread is None:
            logger.warning(
                "IMPRESS_A_MOCK_SPREAD is unset: the mock defaults to 1.0, where "
                "`marginal` never yields and the workflow types stop meaning what "
                "they are named. run_experiments.sh exports 6. Set it before "
                "comparing this run with a sweep."
            )
        else:
            logger.info("[MOCK] IMPRESS_A_MOCK_SPREAD=%s", _spread)

    # A controller that wakes less often than its workflows report cannot see a
    # run in flight, so every per-cycle capability silently does nothing and the
    # arm still produces a plausible-looking number. campaign.yaml ships 5.0,
    # which suits Delta; a mock run lasts ~1.4 s. This is the single
    # misconfiguration that most easily invalidates a sweep, so it is loud.
    if args.multi_arm and ccfg.policy_interval_s > args.report_interval_s:
        logger.warning(
            "policy_interval_s=%.3g is longer than report_interval_s=%.3g: the "
            "controller may never observe a running workflow, and every per-cycle "
            "capability (FINISH/CANCEL) would then do nothing while still reporting "
            "a result. Pass --policy-interval-s well below a workflow's duration.",
            ccfg.policy_interval_s,
            args.report_interval_s,
        )

    ccfg.controller.goal_n = args.goal_n
    ccfg.summary_path = args.summary
    ccfg.workflows.impress.score_floor = args.score_floor
    ccfg.budget.max_concurrent = args.max_concurrent
    ccfg.checkpoint_dir = args.checkpoint_dir
    ccfg.budget.wall_hours = args.wall_hours
    if args.wall_hours:
        # Asked for on the command line, the allocation IS the budget: drop the
        # figures campaign.yaml states, which would otherwise cap a dimension
        # tighter than the allocation (see _spending_for).
        ccfg.budget.spending = {}
    ccfg.budget.on_limit = args.on_limit
    if args.spending_cpu_hours is not None:
        ccfg.budget.spending["cpu_hours"] = args.spending_cpu_hours
    if args.spending_gpu_hours is not None:
        ccfg.budget.spending["gpu_hours"] = args.spending_gpu_hours

    _setup_logging(logging.DEBUG if gcfg.verbose else logging.INFO, args.aucam_log)

    asyncio.run(run(gcfg, ccfg, args.spec, args))


if __name__ == "__main__":
    main()
