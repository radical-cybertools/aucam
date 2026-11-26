"""Run the ROSE campaign under AuCaM.

    python run_campaign.py --experiment 1     # steering across the three flavours
    python run_campaign.py --experiment 2     # a quality bar: N converged surrogates
    python run_campaign.py --experiment 3     # AuCaM steering vs ROSE's own selector
    python run_campaign.py --experiment 1 --hpc   # Delta sizing (see delta_sbatch.sh)

Experiment 1 launches all three ROSE flavours and lets AuCaM's policy decide
which gets resources; it ends when a surrogate reaches the error threshold, or
after controller.goal_n learners have finished.

Experiment 2 replaces that with a quality bar — controller.converged_n
learners must *each* have driven their surrogate below the threshold — which
is what Goal(count=...) expresses.

Experiment 3 runs the steerable flavours against ROSE's AlgorithmSelector and
scopes the goal to the former with Goal(workflows=...), so the question "does
AuCaM's steering get there" is not answered by the selector running alongside.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Run from anywhere: the campaign imports src.aucam from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import CampaignConfig, GlobalConfig, load_campaign, load_global  # noqa: E402
from controller import PARALLEL, SELECTOR, SEQUENTIAL, RoseController  # noqa: E402
from workflows import (  # noqa: E402
    make_algorithm_selector,
    make_parallel_learner,
    make_sequential_learner,
)

from src.aucam import CampaignBudget, CampaignManager, CampaignSpec, WorkflowConfig  # noqa: E402

logger = logging.getLogger("rose_campaign")


def build_spec(
    name: str,
    gcfg: GlobalConfig,
    ccfg: CampaignConfig,
    experiment: int,
) -> CampaignSpec:
    """Wire the controller, budget and the three ROSE workflow types into a spec."""
    ctrl = RoseController(ccfg, experiment=experiment)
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
            spending=ccfg.budget.spending,
        ),
        controller=ctrl,
        workflows=types,
        policy_interval_s=ccfg.policy_interval_s,
        shutdown_timeout_s=ccfg.shutdown_timeout_s,
        checkpoint_dir=ccfg.checkpoint_dir,
    )


def _parser(gcfg: GlobalConfig, ccfg: CampaignConfig) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--experiment", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--hpc", action="store_true", help="use campaign_hpc.yaml")
    p.add_argument("--name", default="rose")
    p.add_argument("--global-config", default=None)
    p.add_argument("--campaign-config", default=None)
    p.add_argument("--engine", choices=["concurrent", "dragon", "radical"], default=gcfg.engine)
    p.add_argument("--max-concurrent", type=int, default=ccfg.budget.max_concurrent)
    p.add_argument("--max-iter", type=int, default=ccfg.rose.max_iter)
    p.add_argument("--mse-threshold", type=float, default=ccfg.rose.mse_threshold)
    p.add_argument("--checkpoint-dir", default=ccfg.checkpoint_dir)
    p.add_argument("--telemetry-dir", default=gcfg.telemetry.dir)
    p.add_argument("-v", "--verbose", action="store_true", default=gcfg.verbose)
    return p


async def _backend(engine: str):
    """The execution backend named by --engine, or None for AuCaM's default."""
    if engine == "dragon":
        from rhapsody.backends.execution.dragon import DragonExecutionBackend  # noqa: PLC0415

        return await DragonExecutionBackend()
    if engine == "radical":
        from rhapsody.backends.execution.radical_pilot import (  # noqa: PLC0415
            RadicalExecutionBackend,
        )

        return await RadicalExecutionBackend({"resource": "local.localhost"})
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
    ccfg.rose.max_iter = args.max_iter
    ccfg.rose.mse_threshold = args.mse_threshold
    ccfg.checkpoint_dir = args.checkpoint_dir

    logging.basicConfig(
        level=logging.DEBUG if gcfg.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
    )

    ccfg.rose.workdir().mkdir(parents=True, exist_ok=True)
    spec = build_spec(f"{args.name}-e{args.experiment}", gcfg, ccfg, args.experiment)
    logger.info(
        "experiment %s: engine=%s max_concurrent=%s max_iter=%s mse<=%s run_dir=%s",
        args.experiment,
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
    return 0 if outcome.exit_reason in ("goals_satisfied", "campaign_idle") else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
