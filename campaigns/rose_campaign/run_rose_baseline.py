"""The baseline: ROSE alone, the way a user ran this campaign before AuCaM.

    python run_rose_baseline.py --seed 1 --results-out results/rose-r1.json

No AuCaM anywhere: one AsyncFlow engine, and for each target ROSE's
``ParallelActiveLearner`` — one learner per strategy — on an equal, fixed
share of the capacity, all targets side by side.  Each learner's batch is
its part of that share (``batch_per_cpu`` points per cpu).  The user's loop
is the one ROSE's examples show, plus what a careful user adds:

* a learner that meets the criterion has its surrogate checked on fresh data
  (the same validation the campaign uses), in the background, while all the
  target's learners keep running;
* if the check passes, the target is done and its learners stop;
* if it fails, that learner carries on with a stricter criterion
  (``stricter_after_failed_validation``), as in the campaign.

ROSE's own criterion stops a learner the first time its reading is under
the bar, and one threshold holds for all learners; to validate without
stopping, and tighten one learner's threshold, the criterion's threshold is
set to 0 (never met) and the loop compares each reading with that learner's
own threshold.

A target is done when its surrogate passes, or when its learners have run
``rose.max_iter`` iterations.  The results file has the same layout as
``run_campaign.py``'s, so ``plot_results.py`` reads both.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import secrets
import time
from pathlib import Path

from config import CampaignConfig, load_campaign, load_global
from mock_learner import labelled
from rose_tasks import fit_score, register_tasks, validate

logger = logging.getLogger("rose_baseline")


async def run_target(flow, cfg: CampaignConfig, target, cpus: float, root: Path) -> dict:
    """One target: ROSE's ParallelActiveLearner until a surrogate passes validation."""
    from rose.al import ParallelActiveLearner

    rose = cfg.rose
    strategies = rose.strategies
    batch = rose.batch_for(cpus / len(strategies))
    dirs = [root / target.name / f"learner-{s}" for s in strategies]
    configs = [rose.own_dir_config(d, s) for d, s in zip(dirs, strategies, strict=True)]

    learner = ParallelActiveLearner(flow)
    # ROSE's criterion task reports each learner's error every iteration;
    # its threshold is 0, never met, so ROSE stops no learner by itself:
    # the loop below keeps a threshold per learner, which ROSE cannot.
    register_tasks(learner, rose, target, root / target.name, batch=batch, threshold=0.0)
    criterion = dict.fromkeys(range(len(strategies)), target.mse_threshold)
    checking: dict[int, asyncio.Task] = {}
    validations: list[dict] = []
    chosen, val = None, None

    async def check(i: int) -> tuple[int, float]:
        # The validation, in the background: the learners keep running.
        return i, await asyncio.to_thread(validate, rose, target, strategies[i], dirs[i])

    t0 = time.monotonic()
    async for state in learner.start(
        parallel_learners=len(strategies), max_iter=rose.max_iter, learner_configs=configs
    ):
        i, mse = state.learner_id, state.metric_value
        if fit_score(mse) is not None and float(mse) <= criterion[i] and i not in checking:
            checking[i] = asyncio.create_task(check(i))
        for j, task in list(checking.items()):
            if not task.done():
                continue
            del checking[j]
            _, v = task.result()
            passed = v <= target.mse_threshold
            validations.append({"strategy": strategies[j], "val_mse": v, "passed": passed})
            logger.info(
                "[%s] %s validated %.2e (bar %s) — %s",
                target.name,
                strategies[j],
                v,
                target.mse_threshold,
                "passed" if passed else "FAILED, carries on with a stricter criterion",
            )
            if passed and chosen is None:
                chosen, val = strategies[j], v
            elif not passed:
                criterion[j] *= cfg.controller.stricter_after_failed_validation
        if chosen is not None:
            learner.stop()  # the target is done: stop its learners
            break
    for task in checking.values():
        task.cancel()
    wall = time.monotonic() - t0
    if chosen is None:  # max_iter: nothing passed
        val = min(
            (validate(rose, target, s, d) for s, d in zip(strategies, dirs, strict=True)),
            default=None,
        )

    labels = {
        s: max(0, labelled(d) - rose.n_labeled) for s, d in zip(strategies, dirs, strict=True)
    }
    return {
        "target": target.name,
        "strategy": chosen,
        "wall_time_s": wall,
        # The share is held for as long as the target runs.
        "cpu_hours": cpus * wall / 3600,
        "cpus": cpus,
        "val_mse": val,
        "validations": validations,
        "learners": [
            {
                "workflow_type": f"rose_{target.name}_{s}",
                "target": target.name,
                "strategy": s,
                "new_labels": n,
                "resources": {"cpus": round(cpus / len(strategies), 3)},
            }
            for s, n in labels.items()
        ],
    }


async def backend(engine: str, task_threads: int):
    """The same execution backend run_campaign.py uses (see there)."""
    if engine == "dragon":
        from rhapsody.backends.execution.dragon import DragonExecutionBackend

        return await DragonExecutionBackend()
    from concurrent.futures import ThreadPoolExecutor

    from rhapsody.backends.execution.concurrent import ConcurrentExecutionBackend

    return await ConcurrentExecutionBackend(ThreadPoolExecutor(max_workers=task_threads))


async def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--hpc", action="store_true", help="use campaign_hpc.yaml")
    p.add_argument("--campaign-config", default=None)
    p.add_argument("--global-config", default=None)
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="the criterion's noise and the stalls, as in run_campaign.py",
    )
    p.add_argument("--engine", choices=["concurrent", "dragon"], default=None)
    p.add_argument("--name", default="rose")
    p.add_argument("--results-out", default=None, help="write this run's results as JSON")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    gcfg = load_global(args.global_config)
    cfg = load_campaign(args.campaign_config, hpc=args.hpc)
    if args.seed is not None:
        cfg.rose.seed = args.seed
    if cfg.rose.seed is None:  # one draw for the run: the noise and stalls must hold still
        cfg.rose.seed = secrets.randbelow(2**31)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
    )

    from radical.asyncflow import WorkflowEngine

    capacity = float(cfg.budget.capacity.get("cpus", 1))
    cpus = capacity / len(cfg.targets)  # the best static split: equal
    root = cfg.rose.workdir(f"{args.name}-{time.strftime('%Y%m%d-%H%M%S')}")
    logger.info(
        "%s: ROSE alone, seed=%s, %s targets on %s cpus (%s each), run_dir=%s",
        args.name,
        cfg.rose.seed,
        len(cfg.targets),
        capacity,
        round(cpus, 2),
        root,
    )

    flow = await WorkflowEngine.create(await backend(args.engine or gcfg.engine, gcfg.task_threads))
    t0 = time.monotonic()
    try:
        records = await asyncio.gather(*(run_target(flow, cfg, t, cpus, root) for t in cfg.targets))
    finally:
        await flow.shutdown()
    wall = time.monotonic() - t0

    delivered = {
        r["target"]: r["val_mse"] <= cfg.target(r["target"]).mse_threshold for r in records
    }
    spent = {"cpu_hours": sum(r["cpu_hours"] for r in records)}
    logger.info("delivered=%s spent=%s wall=%.1f", delivered, spent, wall)

    if args.results_out:
        out = Path(args.results_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "name": args.name,
                    "mode": "rose",
                    "policy": None,
                    "seed": cfg.rose.seed,
                    "exit_reason": "all_targets_done",
                    "targets": [vars(t) for t in cfg.targets],
                    "max_iter": cfg.rose.max_iter,
                    "n_labeled": cfg.rose.n_labeled,
                    "criterion_noise": cfg.rose.criterion_noise,
                    "batch_per_cpu": cfg.rose.batch_per_cpu,
                    "sim_seconds": cfg.rose.sim_seconds,
                    "capacity": dict(cfg.budget.capacity or {}),
                    "spent": spent,
                    "wall_s": wall,
                    "summary": {
                        "delivered": delivered,
                        "val_mse": {r["target"]: r["val_mse"] for r in records},
                    },
                    "per_target": [
                        {k: v for k, v in r.items() if k not in ("learners", "validations")}
                        for r in records
                    ],
                    "workflows": [w for r in records for w in r["learners"]],
                    "events": [
                        {"event": "validation", "target": r["target"], **v}
                        for r in records
                        for v in r["validations"]
                    ],
                },
                indent=2,
                default=str,
            )
        )
        logger.info("results written to %s", out)
    return 0 if all(delivered.values()) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
