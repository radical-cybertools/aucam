#!/usr/bin/env python3
"""
Two ways to run an analysis after a simulation, chosen by the controller.

  Two workflows  The controller launches "analysis" when a "sim" has finished, with
                 the priority it wants.  Here LOW: analyses wait until nothing more
                 important is queued.  Each workflow has its own spending limit.
  One workflow   "sim_then_analysis" chains the same two steps as AsyncFlow blocks.
                 AuCaM sees one workflow: one request, one priority, one spending
                 limit.  The analysis starts as soon as the simulation has finished.

AuCaM needs no setting for the chain.  The dependency is AsyncFlow's: a block that is
given another block's future waits for it.

FIFOSchedulingPolicy makes the controller's priorities decide what runs next.  The
default bandit chooses between workflow types by how well they do instead.

Usage:
  python chained_workflows.py
"""

from __future__ import annotations

import asyncio
import logging
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from radical.asyncflow import WorkflowEngine
from rhapsody.backends import ConcurrentExecutionBackend

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignOutcome,
    CampaignSpec,
    FIFOSchedulingPolicy,
    LaunchPriority,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowReporter,
    WorkflowResult,
)

SIM_CPU_H = 0.002
ANALYSIS_CPU_H = 0.0005


# ── The two steps, used by all three workflows ─────────────────────────────────


async def simulate(flow, seed: int) -> float:
    @flow.function_task
    async def run_sim() -> float:
        await asyncio.sleep(0.1)
        return random.Random(seed).random()

    return await run_sim()


async def analyse(flow, energy: float) -> float:
    @flow.function_task
    async def run_analysis() -> float:
        await asyncio.sleep(0.05)
        return round(1.0 - energy, 3)

    return await run_analysis()


# ── Workflows ──────────────────────────────────────────────────────────────────


async def sim(flow, reporter: WorkflowReporter, context: dict) -> None:
    energy = await simulate(flow, context["seed"])
    await reporter.emit(score=energy, metrics={"cpu_hours": SIM_CPU_H})


async def analysis(flow, reporter: WorkflowReporter, context: dict) -> None:
    score = await analyse(flow, context["energy"])
    await reporter.emit(score=score, metrics={"cpu_hours": ANALYSIS_CPU_H})


async def sim_then_analysis(flow, reporter: WorkflowReporter, context: dict) -> None:
    @flow.block
    async def sim_block() -> float:
        return await simulate(flow, context["seed"])

    @flow.block
    async def analysis_block(energy: float) -> float:
        return await analyse(flow, energy)

    # analysis_block waits for sim_block and gets its result.
    score = await analysis_block(sim_block())
    # One workflow, one total: what both steps have spent.
    await reporter.emit(score=score, metrics={"cpu_hours": SIM_CPU_H + ANALYSIS_CPU_H})


# ── Controller ─────────────────────────────────────────────────────────────────


class ChainController(CampaignController):
    """Runs one urgent case as a chain, and the others as separate workflows."""

    def __init__(self, n_sims: int = 3) -> None:
        super().__init__(goal_type="analysis", goal_n=n_sims)
        self.finished: list[str] = []  # workflow types, in the order they finished
        self._to_launch = [
            LaunchRequest.make("sim", LaunchPriority.NORMAL, context={"seed": seed})
            for seed in range(n_sims)
        ]
        # Needed soon: one HIGH request covers the simulation and its analysis.
        self._to_launch.append(
            LaunchRequest.make("sim_then_analysis", LaunchPriority.HIGH, context={"seed": 99})
        )

    def on_complete(self, result: WorkflowResult) -> None:
        super().on_complete(result)
        self.finished.append(result.workflow_type)
        logging.info(
            "%-18s finished: score %.3f, spent %.4f of %.4f cpu_hours",
            result.workflow_type,
            result.final_score or 0.0,
            result.spent.get("cpu_hours", 0.0),
            result.spending_limit.get("cpu_hours", 0.0),
        )
        if result.workflow_type == "sim" and result.returncode == 0:
            # A separate workflow: its priority, and the sim's result, are set here.
            self._to_launch.append(
                LaunchRequest.make(
                    "analysis", LaunchPriority.LOW, context={"energy": result.final_score}
                )
            )

    def decide(self, obs: dict) -> PolicyResult:
        result = super().decide(obs)
        result.launch_requests += self._to_launch
        self._to_launch = []
        return result


def build_spec() -> CampaignSpec:
    def config(name: str, workflow, cpu_hours: float) -> WorkflowConfig:
        return WorkflowConfig(
            name=name,
            workflow=workflow,
            launch_on_start=False,  # the controller launches everything
            spending_limit={"cpu_hours": cpu_hours},
            resources={"cpus": 1},
        )

    return CampaignSpec(
        name="chained",
        budget=CampaignBudget(
            max_concurrent_workflows=1,  # one at a time, so that the order is easy to see
            max_concurrency_per_workflow=1,
            capacity={"cpus": 1},
            spending={"cpu_hours": 0.05},
        ),
        controller=ChainController(),
        workflows=[
            config("sim", sim, 0.003),
            config("analysis", analysis, 0.001),
            config("sim_then_analysis", sim_then_analysis, 0.004),  # for both steps
        ],
        scheduling_policy=FIFOSchedulingPolicy(),  # priority order, then queue order
        policy_interval_s=0.05,
    )


async def run(spec: CampaignSpec) -> CampaignOutcome:
    flow = await WorkflowEngine.create(backend=await ConcurrentExecutionBackend(name="local"))
    try:
        return await CampaignManager(flow).run(spec)
    finally:
        await flow.shutdown()


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger().setLevel(logging.INFO)
    for name in ("aucam", "radical", "rhapsody"):  # only this script's own lines
        logging.getLogger(name).setLevel(logging.WARNING)
    outcome = asyncio.run(run(build_spec()))
    print(f"\n{outcome.exit_reason}: {outcome.completed}")


if __name__ == "__main__":
    main()
