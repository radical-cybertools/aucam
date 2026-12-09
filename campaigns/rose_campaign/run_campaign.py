"""Run the ROSE campaign: several surrogates, one allocation.

The campaign must deliver a validated surrogate for each of several targets
(campaign_configs/campaign.yaml), using ROSE active learners, on one fixed
capacity, as soon as possible:

    python run_campaign.py --mode parallel               # ROSE alone: a static
                                                         #   split, stop at first success
    python run_campaign.py --policy controller           # AuCaM: the controller kills
    python run_campaign.py --policy bandit               # AuCaM: the bandit assigns cpus
    python run_campaign.py --policy both                 # AuCaM: both
    python run_campaign.py --mode oracle                 # ROSE told the best strategy
                                                         #   in advance: a bound, not a rival

`run_experiments.sh` runs all four, repeated, and draws the figure.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import sys
from pathlib import Path

# Run from anywhere: the campaign imports aucam from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from config import CampaignConfig, GlobalConfig, expand, load_campaign, load_global  # noqa: E402
from controller import (  # noqa: E402
    MODES,
    POLICIES,
    BaselineController,
    SliceController,
    arm_type,
    converged,
    slice_reward,
    validate_type,
)
from workflows import (  # noqa: E402
    make_learner,
    make_oracle_baseline,
    make_parallel_baseline,
    make_validator,
)

from aucam import (  # noqa: E402
    BanditSchedulingPolicy,
    CampaignBudget,
    CampaignManager,
    CampaignSpec,
    FIFOSchedulingPolicy,
    WorkflowConfig,
    WorkflowDependency,
)

logger = logging.getLogger("rose_campaign")


def _ordered_targets(ccfg: CampaignConfig, seed: int | None) -> list:
    """The targets in a shuffled order, the same for every mode at one seed:
    the capacity does not hold every target's learners at once, so whichever
    comes first starts first, and that should not be the config's order."""
    targets = list(ccfg.targets)
    random.Random(seed).shuffle(targets)
    return targets


def build_spec(
    name: str,
    ccfg: CampaignConfig,
    *,
    mode: str = "campaign",
    seed: int | None = None,
    summary_path: str | None = None,
) -> CampaignSpec:
    wcfg = ccfg.workflows
    targets = _ordered_targets(ccfg, seed)
    dependencies: list[WorkflowDependency] = []

    if mode == "campaign":
        ctrl: object = SliceController(ccfg)
        types = []
        for t in targets:
            for strategy in ccfg.rose.strategies:
                types.append(
                    WorkflowConfig(
                        name=arm_type(t.name, strategy),
                        block=make_learner(ccfg, t, strategy),
                        # The controller launches every slice, with its size
                        # and the data it continues from.
                        launch_on_start=False,
                        resources=wcfg.learner_resources,
                        spending_limit=wcfg.learner_spending_limit,
                        stale_timeout_s=wcfg.stale_timeout_s,
                        max_running=1,  # one slice of a learner at a time
                    )
                )
                # A slice that meets ROSE's criterion releases a validation of
                # its surrogate; the validator gets the slice's id as
                # context["source"].
                dependencies.append(
                    WorkflowDependency(
                        source=arm_type(t.name, strategy),
                        target=validate_type(t.name),
                        condition=converged,
                    )
                )
            types.append(
                WorkflowConfig(
                    name=validate_type(t.name),
                    block=make_validator(ccfg, t),
                    launch_on_start=False,
                    resources=wcfg.validator_resources,
                    spending_limit=wcfg.validator_spending_limit,
                    stale_timeout_s=wcfg.stale_timeout_s,
                )
            )
        policy: object = BanditSchedulingPolicy(
            exploration=ccfg.controller.exploration,
            reward_fn=slice_reward(
                ccfg.controller.reward_scale, {t.name: t.mse_threshold for t in ccfg.targets}
            ),
        )
    else:
        ctrl = BaselineController(ccfg)
        make = make_oracle_baseline if mode == "oracle" else make_parallel_baseline
        types = [
            WorkflowConfig(
                name=f"{mode}_{t.name}",
                block=make(ccfg, t),
                launch_on_start=True,
                resources=wcfg.baseline_resources,
                spending_limit=wcfg.baseline_spending_limit,
                stale_timeout_s=wcfg.stale_timeout_s,
            )
            for t in targets
        ]
        policy = FIFOSchedulingPolicy()

    return CampaignSpec(
        name=name,
        budget=CampaignBudget(
            max_concurrent_workflows=ccfg.budget.max_concurrent,
            max_concurrency_per_workflow=ccfg.budget.max_concurrency_per_workflow,
            capacity=ccfg.budget.capacity,
            spending=dict(ccfg.budget.spending or {}),
        ),
        controller=ctrl,
        workflows=types,
        dependencies=dependencies,
        scheduling_policy=policy,
        policy_interval_s=ccfg.policy_interval_s,
        shutdown_timeout_s=ccfg.shutdown_timeout_s,
        summary_path=summary_path,
        checkpoint_dir=ccfg.checkpoint_dir,
    )


def _parser(gcfg: GlobalConfig, ccfg: CampaignConfig) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--mode", choices=MODES, default="campaign")
    p.add_argument(
        "--policy",
        choices=POLICIES,
        default=ccfg.controller.policy,
        help="--mode campaign: how it shares out the cpus (see controller.py); "
        "the other modes ignore it",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=ccfg.rose.seed,
        help="sets the order the targets start in and the criterion's noise, the "
        "same in every mode",
    )
    p.add_argument("--results-out", default=None, help="write this run's results as JSON")
    p.add_argument("--hpc", action="store_true", help="use campaign_hpc.yaml")
    p.add_argument("--name", default="rose")
    p.add_argument("--global-config", default=None)
    p.add_argument("--campaign-config", default=None)
    p.add_argument("--engine", choices=["concurrent", "dragon"], default=gcfg.engine)
    p.add_argument("--checkpoint-dir", default=ccfg.checkpoint_dir)
    p.add_argument(
        "--summary",
        default=ccfg.summary_path,
        help="where to write the campaign summary: a directory, a file, or '' to skip",
    )
    p.add_argument("--telemetry-dir", default=gcfg.telemetry.dir)
    p.add_argument("-v", "--verbose", action="store_true", default=gcfg.verbose)
    return p


async def _backend(engine: str, task_threads: int):
    """The execution backend named by --engine.

    The concurrent one gets an explicit thread pool: the learners' tasks are
    in-process functions, each run in a thread, and AuCaM's default pool has
    only cores + 4 threads — fewer than the learners simulating at once on a
    small machine, which would slow the arm running the most learners.
    """
    if engine == "dragon":
        from rhapsody.backends.execution.dragon import DragonExecutionBackend  # noqa: PLC0415

        return await DragonExecutionBackend()
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    from rhapsody.backends.execution.concurrent import (  # noqa: PLC0415
        ConcurrentExecutionBackend,
    )

    return await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=task_threads))


async def main() -> int:
    # The config files first, so the other options default to *their*
    # values: with --hpc, --campaign-config or --global-config, a default
    # taken from campaign.yaml or global.yaml would override the file asked for.
    files = argparse.ArgumentParser(add_help=False)
    files.add_argument("--hpc", action="store_true")
    files.add_argument("--global-config", default=None)
    files.add_argument("--campaign-config", default=None)
    known, _ = files.parse_known_args()
    gcfg = load_global(known.global_config)
    ccfg = load_campaign(known.campaign_config, hpc=known.hpc)
    args = _parser(gcfg, ccfg).parse_args()
    gcfg.engine = args.engine
    gcfg.verbose = args.verbose
    ccfg.rose.seed = args.seed
    ccfg.controller.policy = args.policy
    ccfg.summary_path = args.summary
    ccfg.checkpoint_dir = expand(args.checkpoint_dir) if args.checkpoint_dir else None

    logging.basicConfig(
        level=logging.DEBUG if gcfg.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
    )

    ccfg.rose.workdir().mkdir(parents=True, exist_ok=True)
    spec = build_spec(
        args.name, ccfg, mode=args.mode, seed=args.seed, summary_path=args.summary or None
    )
    logger.info(
        "%s: mode=%s policy=%s seed=%s targets=%s capacity=%s engine=%s run_dir=%s",
        args.name,
        args.mode,
        args.policy if args.mode == "campaign" else "-",
        args.seed,
        [(t.name, t.mse_threshold) for t in ccfg.targets],
        ccfg.budget.capacity,
        gcfg.engine,
        ccfg.rose.workdir(),
    )

    manager = CampaignManager(
        backend=await _backend(gcfg.engine, gcfg.task_threads),
        enable_telemetry=bool(args.telemetry_dir) or gcfg.telemetry.enabled,
        telemetry_checkpoint_dir=args.telemetry_dir,
    )
    outcome = await manager.run(spec)
    logger.info(
        "exit_reason=%s spent=%s wall=%s", outcome.exit_reason, outcome.spent, outcome.elapsed_s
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
                    "policy": args.policy if args.mode == "campaign" else None,
                    "seed": args.seed,
                    "exit_reason": outcome.exit_reason,
                    "targets": [vars(t) for t in ccfg.targets],
                    "max_iter": ccfg.rose.max_iter,
                    "n_labeled": ccfg.rose.n_labeled,
                    "criterion_noise": ccfg.rose.criterion_noise,
                    "batch_per_cpu": ccfg.rose.batch_per_cpu,
                    "sim_seconds": ccfg.rose.sim_seconds,
                    "capacity": dict(ccfg.budget.capacity or {}),
                    "spent": dict(outcome.spent or {}),
                    "wall_s": outcome.elapsed_s,
                    "summary": outcome.summary,
                    "workflows": ctrl.records,
                    "events": getattr(ctrl, "events", []),
                },
                indent=2,
                default=str,
            )
        )
        logger.info("results written to %s", out)

    expected = ("goals_satisfied", "campaign_idle", "spending_limit")
    return 0 if outcome.exit_reason in expected else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
