"""Run the ROSE campaign under AuCaM.

The experiment asks what a campaign goal is worth, in cpu-hours: how much
compute it takes to reach a good-enough surrogate, against the two ways you
would run the same learners without a campaign manager.

    goal           python run_campaign.py              # stop when the science is in
    single batch   python run_campaign.py --mode none  # run the batch, then end
    no goal        python run_campaign.py --mode budget  # until the allocation is gone

`run_experiments.sh` runs all three, repeated, and draws the figure.

Two further AuCaM capabilities are wired up but are not part of that
comparison, because neither produced a signal on this stand-in (the README
says why): `--policy fifo` swaps the bandit scheduler for first-come, and
`--cancel` stops learners falling behind their peers (`--stall-cancel` adds
AuCaM's own CostCancelRule).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

# Run from anywhere: the campaign imports aucam from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from config import (  # noqa: E402
    CampaignConfig,
    GlobalConfig,
    expand,
    load_campaign,
    load_global,
)
from controller import (  # noqa: E402
    MODES,
    PARALLEL,
    SELECTOR,
    SEQUENTIAL,
    RoseController,
    quality_reward,
)
from workflows import (  # noqa: E402
    make_algorithm_selector,
    make_parallel_learner,
    make_sequential_learner,
)

from aucam import (  # noqa: E402
    BanditSchedulingPolicy,
    CampaignBudget,
    CampaignManager,
    CampaignSpec,
    FIFOSchedulingPolicy,
    WorkflowConfig,
)

logger = logging.getLogger("rose_campaign")


def spending_for(ccfg: CampaignConfig, mode: str) -> dict:
    """The allocation this mode runs under.

    A goal-seeking run stops on its goal, so its allocation is a safety limit.
    A fixed-budget run has no goal and the allocation *is* the experiment, so
    it gets its own, larger number, and the campaign spends all of it.
    """
    if mode == "budget" and ccfg.budget.spending_fixed:
        return dict(ccfg.budget.spending_fixed)
    return dict(ccfg.budget.spending or {})


def build_spec(
    name: str,
    gcfg: GlobalConfig,
    ccfg: CampaignConfig,
    *,
    mode: str = "goals",
    cancel: bool = False,
    stall_cancel: bool = False,
    policy: str = "bandit",
    summary_path: str | None = None,
) -> CampaignSpec:
    """Wire the controller, budget and the three ROSE workflow types into a spec."""
    ctrl = RoseController(ccfg, mode=mode, cancel=cancel, stall_cancel=stall_cancel)
    wcfg = ccfg.workflows

    types = [
        WorkflowConfig(
            name=SEQUENTIAL,
            block=make_sequential_learner(ccfg.rose),
            launch_on_start=True,
            resources=wcfg.sequential_resources,
            spending_limit=wcfg.sequential_spending_limit,
            stale_timeout_s=wcfg.stale_timeout_s,
        ),
        WorkflowConfig(
            name=PARALLEL,
            block=make_parallel_learner(ccfg.rose),
            launch_on_start=True,
            resources=wcfg.parallel_resources,
            spending_limit=wcfg.parallel_spending_limit,
            stale_timeout_s=wcfg.stale_timeout_s,
        ),
        WorkflowConfig(
            name=SELECTOR,
            block=make_algorithm_selector(ccfg.rose),
            launch_on_start=True,
            resources=wcfg.selector_resources,
            spending_limit=wcfg.selector_spending_limit,
            # The selector reports nothing until it is done, so a stale
            # timeout is the only thing that can stop a stuck one.
            stale_timeout_s=wcfg.stale_timeout_s,
        ),
    ]

    return CampaignSpec(
        name=name,
        budget=CampaignBudget(
            max_concurrent_workflows=ccfg.budget.max_concurrent,
            max_concurrency_per_workflow=ccfg.budget.max_concurrency_per_workflow,
            capacity=ccfg.budget.capacity,
            spending=spending_for(ccfg, mode),
        ),
        controller=ctrl,
        workflows=types,
        scheduling_policy=(
            FIFOSchedulingPolicy()
            if policy == "fifo"
            # Not AuCaM's default bandit: that one rewards throughput, which
            # cannot tell these types apart (see controller.quality_reward).
            else BanditSchedulingPolicy(
                exploration=gcfg.scheduling.exploration,
                reward_fn=quality_reward(ccfg),
            )
        ),
        policy_interval_s=ccfg.policy_interval_s,
        shutdown_timeout_s=ccfg.shutdown_timeout_s,
        summary_path=summary_path,
        checkpoint_dir=ccfg.checkpoint_dir,
    )


def _parser(gcfg: GlobalConfig, ccfg: CampaignConfig) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--mode",
        choices=MODES,
        default="goals",
        help="goals: ask for learners and stop on the goal; "
        "budget: ask for learners and spend the whole allocation (no goal); "
        "none: a single batch, no goal",
    )
    p.add_argument(
        "--no-goals",
        dest="mode",
        action="store_const",
        const="none",
        help="deprecated alias for --mode none",
    )
    p.add_argument(
        "--cancel",
        action="store_true",
        help="cancel a learner that is falling behind what its peers reached by the same iteration",
    )
    p.add_argument(
        "--stall-cancel",
        action="store_true",
        help="also apply AuCaM's CostCancelRule, which stops a learner that "
        "spends without improving (see the README on why it is not the "
        "default here)",
    )
    p.add_argument(
        "--policy",
        choices=("bandit", "fifo"),
        default=gcfg.scheduling.policy,
        help="which scheduling policy decides who runs next",
    )
    p.add_argument("--results-out", default=None, help="write this run's results as JSON")
    p.add_argument("--hpc", action="store_true", help="use campaign_hpc.yaml")
    p.add_argument("--name", default="rose")
    p.add_argument("--global-config", default=None)
    p.add_argument("--campaign-config", default=None)
    p.add_argument("--engine", choices=["concurrent", "dragon"], default=gcfg.engine)
    p.add_argument("--max-concurrent", type=int, default=ccfg.budget.max_concurrent)
    p.add_argument("--max-iter", type=int, default=ccfg.rose.max_iter)
    p.add_argument("--mse-threshold", type=float, default=ccfg.rose.mse_threshold)
    p.add_argument("--checkpoint-dir", default=ccfg.checkpoint_dir)
    p.add_argument(
        "--summary",
        default=ccfg.summary_path,
        help="where to write the campaign summary: a directory, a file, or '' to skip (a log line can be lost; the file cannot)",
    )
    p.add_argument("--telemetry-dir", default=gcfg.telemetry.dir)
    p.add_argument("-v", "--verbose", action="store_true", default=gcfg.verbose)
    return p


async def _backend(engine: str):
    """The execution backend named by --engine, or None for AuCaM's default."""
    if engine == "dragon":
        from rhapsody.backends.execution.dragon import DragonExecutionBackend  # noqa: PLC0415

        return await DragonExecutionBackend()
    return None  # AuCaM creates a local concurrent backend itself


async def main() -> int:
    pre_g, pre_c = load_global(), load_campaign()
    args = _parser(pre_g, pre_c).parse_args()

    gcfg = load_global(args.global_config)
    ccfg = load_campaign(args.campaign_config, hpc=args.hpc)

    # CLI overrides win over the YAML.
    gcfg.engine = args.engine
    gcfg.verbose = args.verbose
    ccfg.budget.max_concurrent = args.max_concurrent
    ccfg.summary_path = args.summary
    ccfg.rose.max_iter = args.max_iter
    ccfg.rose.mse_threshold = args.mse_threshold
    ccfg.checkpoint_dir = expand(args.checkpoint_dir) if args.checkpoint_dir else None

    logging.basicConfig(
        level=logging.DEBUG if gcfg.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
    )

    ccfg.rose.workdir().mkdir(parents=True, exist_ok=True)
    spec = build_spec(
        args.name,
        gcfg,
        ccfg,
        mode=args.mode,
        cancel=args.cancel,
        policy=args.policy,
        summary_path=(args.summary or None),
    )
    logger.info(
        "%s: mode=%s policy=%s cancel=%s spending=%s engine=%s "
        "max_concurrent=%s max_iter=%s mse<=%s run_dir=%s",
        args.name,
        args.mode,
        args.policy,
        args.cancel,
        spending_for(ccfg, args.mode),
        gcfg.engine,
        ccfg.budget.max_concurrent,
        ccfg.rose.max_iter,
        ccfg.rose.mse_threshold,
        ccfg.rose.workdir(),
    )

    manager = CampaignManager(
        backend=await _backend(gcfg.engine),
        enable_telemetry=bool(args.telemetry_dir) or gcfg.telemetry.enabled,
        telemetry_checkpoint_dir=args.telemetry_dir,
    )
    outcome = await manager.run(spec)

    logger.info(
        "exit_reason=%s completed=%s spent=%s",
        outcome.exit_reason,
        outcome.completed,
        outcome.spent,
    )
    logger.info("summary=%s", outcome.summary)

    if args.results_out:
        ctrl = spec.controller
        out = Path(args.results_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "name": args.name,
                    "mode": args.mode,
                    "cancel": args.cancel,
                    "stall_cancel": args.stall_cancel,
                    "policy": args.policy,
                    "exploration": gcfg.scheduling.exploration,
                    "exit_reason": outcome.exit_reason,
                    "mse_threshold": ccfg.rose.mse_threshold,
                    "max_iter": ccfg.rose.max_iter,
                    "n_labeled": ccfg.rose.n_labeled,
                    "noise": ccfg.rose.noise,
                    "budget": spending_for(ccfg, args.mode),
                    "capacity": dict(ccfg.budget.capacity or {}),
                    "max_concurrent": ccfg.budget.max_concurrent,
                    "spent": dict(outcome.spent or {}),
                    "summary": outcome.summary,
                    "workflows": ctrl.records,
                },
                indent=2,
                default=str,
            )
        )
        logger.info("results written to %s", out)

    # spending_limit is a legitimate end, not a failure: it is how a campaign
    # with no goal stops, and in `--mode budget` it is the expected ending.
    expected = ("goals_satisfied", "campaign_idle", "spending_limit")
    return 0 if outcome.exit_reason in expected else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
