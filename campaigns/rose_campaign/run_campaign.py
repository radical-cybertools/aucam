"""Run the ROSE campaign with AuCaM: several surrogates, one allocation.

The campaign must deliver a validated surrogate for each of several targets
(campaign_configs/campaign.yaml), using ROSE active learners, on one fixed
capacity, as soon as possible:

    python run_campaign.py --policy controller   # equal cpus; the controller kills
    python run_campaign.py --policy bandit       # the bandit sizes each learner's cpus
    python run_campaign.py --policy both         # both

The baseline — the same learners with ROSE alone, no AuCaM — is
run_rose_baseline.py.  `run_experiments.sh` runs all four, repeated, and
draws the figure.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import secrets
import sys
from pathlib import Path

# Run from anywhere: the campaign imports aucam from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from config import (  # noqa: E402
    HERE,
    CampaignConfig,
    GlobalConfig,
    expand,
    load_campaign,
    load_global,
)
from controller import (  # noqa: E402
    POLICIES,
    SliceController,
    arm_type,
    converged,
    slice_reward,
    validate_type,
)
from radical.asyncflow import WorkflowEngine  # noqa: E402
from ranked_bandit import RankedBanditPolicy  # noqa: E402
from workflows import make_learner, make_validator  # noqa: E402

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
    """The targets in a shuffled order, the same for every policy at one
    seed: whichever comes first is launched first, and that should not
    always be the config's order."""
    targets = list(ccfg.targets)
    random.Random(seed).shuffle(targets)
    return targets


def build_spec(
    name: str,
    ccfg: CampaignConfig,
    *,
    seed: int | None = None,
    summary_path: str | None = None,
) -> CampaignSpec:
    wcfg = ccfg.workflows
    targets = _ordered_targets(ccfg, seed)
    dependencies: list[WorkflowDependency] = []
    ctrl = SliceController(ccfg)
    types = []
    for t in targets:
        for strategy in ccfg.rose.strategies:
            types.append(
                WorkflowConfig(
                    name=arm_type(t.name, strategy),
                    workflow=make_learner(ccfg, t, strategy),
                    # The controller launches every slice, with its size
                    # and the data it continues from.
                    launch_on_start=False,
                    resources=wcfg.learner_resources,
                    cost_rate=_derived_cost_rate(wcfg.learner_resources),
                    spending_limit=wcfg.learner_spending_limit,
                    stale_timeout_s=wcfg.stale_timeout_s,
                    max_running=1,  # one slice of a learner at a time
                )
            )
            # A slice that converges releases a validation of its
            # surrogate; the validator gets the slice's id as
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
                workflow=make_validator(ccfg, t),
                launch_on_start=False,
                resources=wcfg.validator_resources,
                cost_rate=_derived_cost_rate(wcfg.validator_resources),
                spending_limit=wcfg.validator_spending_limit,
                stale_timeout_s=wcfg.stale_timeout_s,
            )
        )
    c = ccfg.controller
    if c.policy == "controller":
        # No bandit: the slices launch in the order the controller asks.
        policy: object = FIFOSchedulingPolicy()
    else:
        policy = RankedBanditPolicy(
            weights=c.rank_weights,
            exploration=c.exploration,
            reward_fn=slice_reward(c.reward_scale, {t.name: t.mse_threshold for t in ccfg.targets}),
        )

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
    p.add_argument(
        "--policy",
        choices=POLICIES,
        default=ccfg.controller.policy,
        help="how the campaign shares out the cpus (see controller.py)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=ccfg.rose.seed,
        help="sets the criterion's noise and the stalls (as in run_rose_baseline.py), "
        "and the order the targets are launched in",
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
        help="where to write the campaign summary: a directory (trailing /), a file, "
        "or '' to skip; relative to this campaign's directory",
    )
    p.add_argument("--telemetry-dir", default=gcfg.telemetry.dir)
    p.add_argument("-v", "--verbose", action="store_true", default=gcfg.verbose)
    return p


async def _backend(engine: str, task_threads: int):
    """The execution backend named by --engine.

    The concurrent one gets an explicit thread pool: the learners' tasks are
    in-process functions, each run in a thread, and Python's default pool has
    only cores + 4 threads (at most 32) — fewer than the learners simulating at once on a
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
    if args.seed is None:  # one draw for the run: the noise and stalls must hold still
        args.seed = secrets.randbelow(2**31)
    ccfg.rose.seed = args.seed
    ccfg.controller.policy = args.policy
    if args.summary:
        summary = Path(expand(args.summary))
        ccfg.summary_path = str(HERE / summary) + ("/" if args.summary.endswith("/") else "")
    else:
        ccfg.summary_path = None
    ccfg.checkpoint_dir = expand(args.checkpoint_dir) if args.checkpoint_dir else None

    logging.basicConfig(
        level=logging.DEBUG if gcfg.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
    )

    ccfg.rose.workdir().mkdir(parents=True, exist_ok=True)
    spec = build_spec(args.name, ccfg, seed=args.seed, summary_path=ccfg.summary_path)
    logger.info(
        "%s: policy=%s seed=%s targets=%s capacity=%s engine=%s run_dir=%s",
        args.name,
        args.policy,
        args.seed,
        [(t.name, t.mse_threshold) for t in ccfg.targets],
        ccfg.budget.capacity,
        gcfg.engine,
        ccfg.rose.workdir(),
    )

    flow = await WorkflowEngine.create(backend=await _backend(gcfg.engine, gcfg.task_threads))
    manager = CampaignManager(
        flow,
        enable_telemetry=bool(args.telemetry_dir) or gcfg.telemetry.enabled,
        telemetry_checkpoint_dir=args.telemetry_dir,
    )
    try:
        outcome = await manager.run(spec)
    finally:
        await flow.shutdown()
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
                    "mode": "campaign",
                    "policy": args.policy,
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
