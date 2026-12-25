"""Run the IMPECCABLE campaign under AuCaM: N confirmed leads for one target.

Four stage workflow types -- ml1, dock, cg, fg -- run the IMPECCABLE funnel
(ML1 surrogate -> docking -> ESMACS-CG -> DeepDriveMD + ESMACS-FG) on the
mini-app's own workload: `targets` targets, `budget` units each.  AuCaM's
controller decides which compound is promoted to the expensive stage, on which
target, and what to cancel; its scheduler decides what starts next and with
how many CPUs.  The campaign ends with a confirmed lead for every target.

    the mini-app      --mode split --no-pool
    + one pool        --mode split
    pipeline flood    --mode steer --promote threshold --no-cancel --no-rate-limit
    + a search        --mode steer --promote threshold --no-cancel --scheduler fifo
    + promote, cancel --mode steer --promote rank --scheduler fifo
    + AuCaM scheduler --mode steer --promote rank --scheduler impeccable

`run_experiments.sh` runs the five, repeated over seeds, and tabulates them.

Needs the mini-app: IMPECCABLE_DIR=<workflow-mini-apps>/examples/agentic-impeccable
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

# Run from anywhere: the campaign imports aucam from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # noqa: E402
    CampaignConfig,
    GlobalConfig,
    expand,
    load_campaign,
    load_global,
)
from radical.asyncflow import WorkflowEngine  # noqa: E402

from aucam import (  # noqa: E402
    CampaignBudget,
    CampaignManager,
    CampaignSpec,
    WorkflowConfig,
)

logger = logging.getLogger("impeccable_campaign")


def build_spec(name: str, ccfg: CampaignConfig, *, summary_path: str | None = None):
    from controller import ImpeccableController  # noqa: PLC0415
    from funnel import STAGES, Funnel  # noqa: PLC0415
    from scheduler import make_policy  # noqa: PLC0415
    from workflows import make_stage_block  # noqa: PLC0415

    cfg = ccfg.impeccable.load_workload()
    c = ccfg.controller
    funnel = Funnel(cfg, pooled=c.pooled)
    ctrl = ImpeccableController(
        funnel,
        mode=c.mode,
        promote=c.promote,
        cancel=c.cancel,
        p_admit=c.p_admit,
        p_cancel=c.p_cancel,
        fg_slots=c.fg_slots,
        ready_keep=c.ready_keep,
        lookahead=c.lookahead,
        rate_limit=c.rate_limit,
    )
    cap = float(ccfg.budget.capacity.get("cpus", 1))
    policy = make_policy(ccfg.scheduler, cap)

    def fixed(stage: str) -> dict:
        """A stage's fixed resources under --scheduler fifo, never more than the
        campaign's capacity: a workflow asking for more could never start."""
        res = dict(ccfg.stages[stage].resources or {})
        if res.get("cpus") is not None:
            res["cpus"] = min(float(res["cpus"]), cap)
        return res

    types = [
        WorkflowConfig(
            name=stage,
            workflow=make_stage_block(stage, funnel, time_scale=ccfg.impeccable.time_scale),
            launch_on_start=False,  # the controller launches
            resources=fixed(stage),
            cost_rate=_derived_cost_rate(fixed(stage)),
            spending_limit=ccfg.stages[stage].spending_limit,
            stale_timeout_s=ccfg.stages[stage].stale_timeout_s,
            learn=False,  # fixed amounts: sizing is the scheduler's, or the config's
        )
        for stage in STAGES
    ]
    spec = CampaignSpec(
        name=name,
        budget=CampaignBudget(
            max_concurrent_workflows=ccfg.budget.max_concurrent,
            max_concurrency_per_workflow=ccfg.budget.max_concurrency_per_workflow,
            capacity=ccfg.budget.capacity,
            spending=dict(ccfg.budget.spending or {}),
        ),
        controller=ctrl,
        workflows=types,
        scheduling_policy=policy,
        policy_interval_s=ccfg.policy_interval_s,
        shutdown_timeout_s=ccfg.shutdown_timeout_s,
        summary_path=summary_path,
        checkpoint_dir=ccfg.checkpoint_dir,
    )
    return spec, funnel, policy


def _parser(gcfg: GlobalConfig, ccfg: CampaignConfig) -> argparse.ArgumentParser:
    c = ccfg.controller
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--mode",
        choices=("split", "steer"),
        default=c.mode,
        help="split: the mini-app (a coordinator and its own units per target); "
        "steer: AuCaM's controller on one pool of units",
    )
    p.add_argument("--scheduler", choices=("fifo", "impeccable"), default=ccfg.scheduler)
    p.add_argument(
        "--no-cancel",
        dest="cancel",
        action="store_false",
        default=c.cancel,
        help="steer without cancelling hopeless fg workflows",
    )
    p.add_argument(
        "--promote",
        choices=("threshold", "rank"),
        default=c.promote,
        help="steer: promote to fg by the mini-app's fixed CG threshold, "
        "or by P(lead), neediest target first",
    )
    p.add_argument(
        "--no-pool",
        dest="pooled",
        action="store_false",
        default=c.pooled,
        help="steer with the mini-app's per-target units instead of one pool",
    )
    p.add_argument("--p-admit", type=float, default=c.p_admit)
    p.add_argument("--p-cancel", type=float, default=c.p_cancel)
    p.add_argument(
        "--fg-slots", type=int, default=c.fg_slots, help="steer+rank: fg runs at a time per target"
    )
    p.add_argument(
        "--no-rate-limit",
        dest="rate_limit",
        action="store_false",
        default=c.rate_limit,
        help="steer: promote every qualifying compound at once, as a pipeline does",
    )
    p.add_argument(
        "--ready-keep",
        type=int,
        default=c.ready_keep,
        help="steer: compounds worth promoting to keep per target",
    )
    p.add_argument("--targets", type=int, default=None, help="override the workload's target count")
    p.add_argument(
        "--cpus",
        type=float,
        default=ccfg.budget.capacity.get("cpus"),
        help="the campaign's CPU capacity",
    )
    p.add_argument("--seed", type=int, default=None, help="the run seed: picks the target")
    p.add_argument("--time-scale", type=float, default=ccfg.impeccable.time_scale)
    p.add_argument("--results-out", default=None, help="write this run's results as JSON")
    p.add_argument("--hpc", action="store_true", help="use campaign_hpc.yaml")
    p.add_argument("--name", default="impeccable")
    p.add_argument("--global-config", default=None)
    p.add_argument("--campaign-config", default=None)
    p.add_argument("--engine", choices=["concurrent", "dragon"], default=gcfg.engine)
    p.add_argument("--checkpoint-dir", default=ccfg.checkpoint_dir)
    p.add_argument("--summary", default=ccfg.summary_path)
    p.add_argument("--telemetry-dir", default=gcfg.telemetry.dir)
    p.add_argument("-v", "--verbose", action="store_true", default=gcfg.verbose)
    return p


async def _backend(engine: str):
    if engine == "dragon":
        from rhapsody.backends.execution.dragon import DragonExecutionBackend  # noqa: PLC0415

        return await DragonExecutionBackend()
    from rhapsody.backends.execution.concurrent import (  # noqa: PLC0415
        ConcurrentExecutionBackend,
    )

    return await ConcurrentExecutionBackend()


async def _derived_cost_rate(resources: dict) -> dict:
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


def main() -> int:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--global-config")
    pre.add_argument("--campaign-config")
    pre.add_argument("--hpc", action="store_true")
    known, _ = pre.parse_known_args()
    gcfg = load_global(known.global_config)
    ccfg = load_campaign(known.campaign_config, hpc=known.hpc)
    args = _parser(gcfg, ccfg).parse_args()

    gcfg.engine, gcfg.verbose = args.engine, args.verbose
    c = ccfg.controller
    c.mode, c.cancel, c.pooled = args.mode, args.cancel, args.pooled
    c.promote, c.p_admit, c.p_cancel, c.fg_slots = (
        args.promote,
        args.p_admit,
        args.p_cancel,
        args.fg_slots,
    )
    c.ready_keep, c.rate_limit = args.ready_keep, args.rate_limit
    ccfg.scheduler = args.scheduler
    ccfg.budget.capacity = {**ccfg.budget.capacity, "cpus": args.cpus}
    ccfg.impeccable.time_scale = args.time_scale
    if args.seed is not None:
        ccfg.impeccable.overrides = {**ccfg.impeccable.overrides, "seed": args.seed}
    if args.targets is not None:
        ccfg.impeccable.overrides = {**ccfg.impeccable.overrides, "targets": args.targets}
    ccfg.summary_path = args.summary
    ccfg.checkpoint_dir = expand(args.checkpoint_dir) if args.checkpoint_dir else None

    logging.basicConfig(
        level=logging.DEBUG if gcfg.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
    )

    ccfg.impeccable.ensure_importable()  # before the backend: Dragon workers inherit it
    spec, funnel, policy = build_spec(args.name, ccfg, summary_path=(args.summary or None))
    cfg = funnel.cfg
    ctrl = spec.controller
    logger.info(
        "%s: mode=%s promote=%s pooled=%s scheduler=%s cancel=%s targets=%s units=%s "
        "cpus=%s seed=%s kernel=%s time_scale=%s engine=%s",
        args.name,
        c.mode,
        ctrl.promote,
        funnel.pooled,
        ccfg.scheduler,
        c.cancel and c.mode == "steer",
        funnel.n_targets,
        funnel.total_units,
        args.cpus,
        cfg.seed,
        cfg.kernel,
        ccfg.impeccable.time_scale,
        gcfg.engine,
    )

    flow = await WorkflowEngine.create(backend=await _backend(gcfg.engine))
    manager = CampaignManager(
        flow,
        enable_telemetry=bool(args.telemetry_dir) or gcfg.telemetry.enabled,
        telemetry_checkpoint_dir=args.telemetry_dir,
    )
    t0 = time.monotonic()
    try:
        outcome = await manager.run(spec)
    finally:
        await flow.shutdown()
    wall = time.monotonic() - t0
    summary = ctrl.get_summary()
    logger.info("exit_reason=%s spent=%s wall=%.1fs", outcome.exit_reason, outcome.spent, wall)
    logger.info("impeccable=%s", {k: v for k, v in summary.items() if k != "first_lead"})

    if args.results_out:
        out = Path(args.results_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "name": args.name,
                    "mode": c.mode,
                    "promote": ctrl.promote,
                    "pooled": funnel.pooled,
                    "scheduler": ccfg.scheduler,
                    "cancel": c.cancel and c.mode == "steer",
                    "seed": cfg.seed,
                    "targets": funnel.n_targets,
                    "cpus": args.cpus,
                    "time_scale": ccfg.impeccable.time_scale,
                    "exit_reason": outcome.exit_reason,
                    "wall_s": wall,
                    "spent": dict(outcome.spent or {}),
                    "impeccable": summary,
                    "aucam_summary": outcome.summary,
                    "workflows": ctrl.records,
                    "timeline": ctrl.timeline,
                    "sizing": getattr(policy, "decisions", []),
                    "leads": funnel.leads,
                },
                indent=2,
                default=str,
            )
        )
        logger.info("results written to %s", out)

    return 0 if outcome.exit_reason in ("goals_satisfied", "campaign_idle", "spending_limit") else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
