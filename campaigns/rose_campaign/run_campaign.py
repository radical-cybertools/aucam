"""Run the ROSE campaign: several surrogates, one allocation.

The campaign must deliver a validated surrogate for each of several targets
(campaign_configs/campaign.yaml), using ROSE's active learners, on one shared
allocation.  Three ways to run it, the same targets, capacity and learners:

    python run_campaign.py --mode selector   # ROSE AlgorithmSelector per target
    python run_campaign.py --mode parallel   # ROSE ParallelActiveLearner per target,
                                             #   stopped at the first success
    python run_campaign.py                   # AuCaM steering ROSE learners

In both baselines ROSE makes every decision and AuCaM only runs the
workflows and accounts for them; `run_experiments.sh` runs all three,
repeated, and draws the figure.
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
    BaselineController,
    MultiTargetController,
    converged,
    learn_type,
    validate_type,
)
from workflows import (  # noqa: E402
    make_learner,
    make_parallel_baseline,
    make_selector_baseline,
    make_validator,
)

from aucam import (  # noqa: E402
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
        ctrl: object = MultiTargetController(ccfg, order=[t.name for t in targets])
        types = []
        for t in targets:
            types.append(
                WorkflowConfig(
                    name=learn_type(t.name),
                    block=make_learner(ccfg, t),
                    # The controller launches every learner, with its strategy
                    # and warm start in the request's context.
                    launch_on_start=False,
                    supports_pause=True,
                    resources=wcfg.learner_resources,
                    spending_limit=wcfg.learner_spending_limit,
                    stale_timeout_s=wcfg.stale_timeout_s,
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
            # A learner that meets ROSE's criterion releases a validation of
            # its surrogate; the validator gets the learner's id as
            # context["source"].
            dependencies.append(
                WorkflowDependency(
                    source=learn_type(t.name),
                    target=validate_type(t.name),
                    condition=lambda r, thr=t.mse_threshold: converged(r, thr),
                )
            )
    else:
        ctrl = BaselineController(ccfg)
        make = make_selector_baseline if mode == "selector" else make_parallel_baseline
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
        # First come, first served in every mode: the campaign's decisions
        # are the controller's, made in the open, not the scheduler's.
        scheduling_policy=FIFOSchedulingPolicy(),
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
    p.add_argument("--seed", type=int, default=ccfg.rose.seed, help="seed for draws and order")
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
    gcfg.engine = args.engine
    gcfg.verbose = args.verbose
    ccfg.rose.seed = args.seed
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
        "%s: mode=%s seed=%s targets=%s capacity=%s engine=%s run_dir=%s",
        args.name,
        args.mode,
        args.seed,
        [(t.name, t.sharpness, t.mse_threshold) for t in ccfg.targets],
        ccfg.budget.capacity,
        gcfg.engine,
        ccfg.rose.workdir(),
    )

    manager = CampaignManager(
        backend=await _backend(gcfg.engine),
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
                    "seed": args.seed,
                    "exit_reason": outcome.exit_reason,
                    "targets": [vars(t) for t in ccfg.targets],
                    "max_iter": ccfg.rose.max_iter,
                    "n_labeled": ccfg.rose.n_labeled,
                    "noise": ccfg.rose.noise,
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
