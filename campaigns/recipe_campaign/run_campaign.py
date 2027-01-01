"""Start a campaign:  python run_campaign.py          uses the recipe in campaign.yaml
                      python run_campaign.py matpes   uses another one, just for this run

From AuCaM: CampaignSpec, WorkflowConfig, CampaignBudget, CampaignManager and their options.
Made up: the 0.5 s and 3 s timings near the end of build_spec."""

import asyncio
import inspect
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml
from aucam import CampaignBudget, CampaignManager, CampaignSpec, WorkflowConfig
from radical.asyncflow import WorkflowEngine
from rhapsody.backends import ConcurrentExecutionBackend

from controller import LabelController
from runner import find_recipe, label_one


def build_spec(cfg, catalog):
    entry = catalog[cfg["recipe"]]
    params = {**entry.get("params", {}), **cfg.get("params", {})}

    # Check the recipe's inputs now, before any CPU time is spent.
    # A missing one (such as MatPES's "level") stops here with a clear message.
    inspect.signature(find_recipe(entry["recipe"])).bind("atoms", **params)

    # One folder of labels per recipe. A structure that already has a label is skipped,
    # so running the same command again carries on where it stopped.
    todo, done = {}, 0
    for f in sorted(Path(cfg["structures"]).resolve().glob("*.vasp")):
        label_file = Path("labels", cfg["recipe"], f.stem + ".json").resolve()
        if label_file.exists():
            done += 1
        else:
            todo[f.stem] = {"address": entry["recipe"], "params": params,
                            "structure_file": str(f), "label_file": str(label_file)}
    wanted = cfg["labels_wanted"] - done
    if wanted <= 0 or not todo:
        sys.exit(f"Nothing to do: {done} labels are already in labels/{cfg['recipe']}")

    return CampaignSpec(
        name=f"label-{cfg['recipe']}",
        controller=LabelController(todo, wanted, cfg["max_tries"]),
        workflows=[WorkflowConfig(
            name="label", workflow=label_one,
            launch_on_start=False,        # the controller asks for every run itself
            learn=False,                  # keep the cpus and limit below exactly as written
            resources={"cpus": cfg["run"]["cpus"]},
            spending_limit={"cpu_hours": cfg["run"]["cpu_hours"]},
        )],
        budget=CampaignBudget(
            max_concurrent_workflows=cfg["budget"]["at_once"],
            max_concurrency_per_workflow=cfg["budget"]["at_once"],
            spending={"cpu_hours": cfg["budget"]["cpu_hours"]},
        ),
        policy_interval_s=0.5,            # how often AuCaM asks the controller to decide
        idle_exit_s=3,                    # end if nothing is running or waiting for 3 s
    )


async def main():
    cfg = yaml.safe_load(Path("campaign.yaml").read_text())
    catalog = yaml.safe_load(Path("catalog.yaml").read_text())
    if len(sys.argv) > 1:
        cfg["recipe"] = sys.argv[1]
    spec = build_spec(cfg, catalog)

    # The engine decides where tasks run: here, in separate processes on this computer.
    pool = ProcessPoolExecutor(cfg["budget"]["at_once"])
    flow = await WorkflowEngine.create(backend=await ConcurrentExecutionBackend(pool))
    try:
        out = await CampaignManager(flow).run(spec)
    finally:
        await flow.shutdown()
    print(f"\n{cfg['recipe']}: ended because {out.exit_reason}, labels {out.completed.get('label', 0)}, "
          f"failed runs {out.failed.get('label', 0)}, gave up on {out.summary['gave_up']}")


if __name__ == "__main__":
    asyncio.run(main())
