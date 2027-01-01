#!/usr/bin/env python3
"""
AuCaM Demo — all capabilities in one file, runs anywhere.

Two simulation arms compete.  The bandit learns which arm finds better scores;
the controller cancels low-scoring runs early; a dependency triggers an analysis
worker after every successful sim.

Capabilities shown:
  Workflow types       fast_sim (quick, 70% converge) and precise_sim (slower, 90% converge)
  Scoring              Each sim emits a score every step; AuCaM evaluates it each policy cycle
  CancelRule           Sims scoring below 0.3 are cancelled automatically
  WorkflowDependency   Each successful sim triggers one analysis run
  Scheduling policies  bandit (out of box), science (custom reward_fn), fifo, bandit_tight, custom
  CampaignBudget       Max concurrent workflows + cpu_hours spending cap
  Custom controller    Tracks best score; ends the campaign after N analyses
  Self-reported budget Workflows report cpu_hours in emit() for accurate charging
  Per-workflow limits  Each workflow gets a spending_limit and resources from AuCaM
                       (context["spending_limit"], context["resources"]) and stays within
                       them; --overspend makes precise_sim ignore its spending limit, which
                       AuCaM cancels it for; --overcpu makes it use twice its CPUs, which
                       AuCaM tolerates and charges as usual
  Named backends       The engine has two: sims run on "compute", analyses on "local".
                       --missing-backend leaves "local" out, and AuCaM refuses to start
  Workflows added      --refine: a good sim makes the controller add a new workflow type,
  while running        which continues from that sim's score until the goal is reached

Scheduling policies (see scheduler.py):
  bandit        — UCB1, reward = 1 for any completion.  Learns which arm succeeds more often.
  science       — UCB1, reward = final_score.  Learns which arm finds BETTER scores.
  bandit_tight  — UCB1 with low exploration (c=0.5); faster exploitation.
  custom        — recency-bias subclass of SchedulingPolicy.
  fifo          — no learning; queue order.
  learn         — the bandit, plus a learner for how much each sim gets.

Usage:
  python run_campaign.py                    # single campaign, bandit policy
  python run_campaign.py --policy science   # science-adapted bandit
  python run_campaign.py --policy custom    # custom SchedulingPolicy subclass
  python run_campaign.py -v                 # verbose: every launch and cycle
  python run_campaign.py --overspend        # precise_sim ignores its budget → cancelled
  python run_campaign.py --overcpu          # precise_sim uses 2× its CPUs → tolerated
  python run_campaign.py --missing-backend  # the engine lacks a backend → refused
  python run_campaign.py --refine           # the controller adds workflow types as it runs
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from radical.asyncflow import WorkflowEngine
from rhapsody.backends.execution.concurrent import ConcurrentExecutionBackend
from scheduler import make_policy

from aucam import (
    BanditSchedulingPolicy,
    CampaignBudget,
    CampaignController,
    CampaignDecision,
    CampaignManager,
    CampaignSpec,
    CancelRule,
    Goal,
    LaunchPriority,
    LaunchRequest,
    LaunchRule,
    PolicyResult,
    WorkflowConfig,
    WorkflowDependency,
    WorkflowReporter,
    WorkflowResult,
)

# ── Workflows ──────────────────────────────────────────────────────────────────
#
# Each step of a synthetic sim costs a fixed amount of CPU time, reported as a
# running cpu_hours total in every emit().  AuCaM passes each workflow its spending
# limit in context["spending_limit"]; a well-behaved workflow sizes its work to
# fit and stops before it would exceed it.  A workflow that ignores its limit is
# cancelled by AuCaM once its reported spending passes the limit.

H = 3600.0  # seconds per hour
STEP_S = 0.05  # wall time of one sim step, seconds
# --bad-reports: a step must outlast one policy cycle (policy_interval_s=0.5),
# or the next report overwrites the broken one before AuCaM ever reads it.
BAD_REPORT_STEP_S = 0.6
FAST_STEP_CPU_H = 0.0002  # CPU-hours per step
PRECISE_STEP_CPU_H = 0.0003
REFINE_STEPS = 12
REFINE_STEP_CPU_H = 0.0002
# CPUs one run of each sim is built to use.
FAST_CPUS = 1
PRECISE_CPUS = 2
ANALYSIS_S = 0.08
ANALYSIS_CPU_H = 0.0001


def _cpu_limit(context: dict | None) -> float:
    """This run's cpu_hours limit from AuCaM (inf when it has none)."""
    return float((context or {}).get("spending_limit", {}).get("cpu_hours", math.inf))


# ── Demo: a workflow that reports malformed values ─────────────────────────
# A report comes from workflow code, so any field may hold the wrong type.
# AuCaM used to read reports with bare float() / .split(), so one bad value
# ended the whole campaign.  Now reporter.clean_report() fixes or drops the
# value and warns once per workflow and field ("[REPORT] ..."), and the
# campaign carries on.  --bad-reports makes fast_sim break one field per step
# so you can watch each path: the [REPORT] warnings, then the campaign
# finishing normally with cycle_errors=0 in the SUMMARY line.
# One wrong field per step.  clean_report() warns once per workflow AND field,
# so each step breaks a different field; two bad cpu_hours in one workflow
# would give one warning, not two.  Some fixes are silent by design: a numeric
# string is a number, and an int node_id is a usable name.
_BAD_REPORT_FIELDS = [
    # label                           metrics                                     iteration
    (
        "cpu_hours as a numeric string (fixed silently)",
        lambda m: {**m, "cpu_hours": str(m["cpu_hours"])},
        None,
    ),
    ("cpu_hours not a number (warn, dropped)", lambda m: {**m, "cpu_hours": "n/a"}, None),
    ("node_id as an int (fixed silently)", lambda m: {**m, "node_id": 42}, None),
    ("metrics not a dict (warn, emptied)", lambda m: "this is not a dict", None),
    ("gpu_hours infinite (warn, dropped)", lambda m: {**m, "gpu_hours": float("inf")}, None),
    ("iteration not an integer (warn, 0)", lambda m: m, 1.5),
    (
        "cpus_in_use as a numeric string (fixed silently)",
        lambda m: {**m, "cpus_in_use": str(m["cpus_in_use"])},
        None,
    ),
    (
        "cpus_in_use not a number (warn, dropped)",
        lambda m: {**m, "cpus_in_use": "two"},
        None,
    ),
]


def _below(score, threshold: float) -> bool:
    """True when `score` is a number under `threshold` (text and None are not)."""
    return isinstance(score, (int, float)) and not isinstance(score, bool) and score < threshold


def _corrupt_report(metrics: dict, step: int):
    """Break one field of a report. Returns (label, metrics, iteration)."""
    label, bad_metrics, bad_iteration = _BAD_REPORT_FIELDS[step % len(_BAD_REPORT_FIELDS)]
    return label, bad_metrics(metrics), step if bad_iteration is None else bad_iteration


def make_sim(
    arm: str,
    steps: int,
    step_cpu_h: float,
    p_converge: float,
    cpus: float = 1,
    respect_limit: bool = True,
    overuse_cpus: bool = False,
    bad_reports: bool = False,
    bad_score: bool = False,
    start: float = 0.5,
):
    """A synthetic sim: ``steps`` steps of ``step_cpu_h`` each, ~``p_converge`` convergence.

    It is built to use ``cpus`` CPUs, or twice that with ``overuse_cpus``, and
    reports what it uses as cpus_in_use.  It takes no more than AuCaM gives it
    (context["resources"]["cpus"]), and does not report that amount as its use:
    AuCaM learns from the reports, plus 25 %, so the next runs would be given
    more every time.  Its score starts at ``start``.
    """
    up, down = (0.06, -0.10) if arm == "fast" else (0.04, -0.08)

    async def sim(flow, reporter: WorkflowReporter, context: dict) -> None:
        # The work itself: an AsyncFlow task on the campaign's engine.  It names
        # no backend, so it runs on the engine's first one, "compute".
        @flow.function_task
        async def sim_step(seconds: float) -> None:
            await asyncio.sleep(seconds)

        limit = _cpu_limit(context)
        given = float(context.get("resources", {}).get("cpus", cpus))
        in_use = 2 * cpus if overuse_cpus else min(cpus, given)
        score = start
        converging = random.random() < p_converge
        spent = 0.0
        for step in range(steps):
            # AuCaM sends CANCEL before cancelling (cancel_grace_s below): stop
            # cleanly, reporting what was spent.
            if await reporter.poll() == CampaignDecision.CANCEL:
                logging.info("[%s] CANCEL received at step %d — stopping", arm, step)
                return
            if respect_limit and spent + step_cpu_h > limit + 1e-12:  # float tolerance
                logging.info(
                    "[%s] stopping at step %d to stay within %.4f cpu_hours", arm, step, limit
                )
                break
            await sim_step(BAD_REPORT_STEP_S if bad_reports else STEP_S)
            spent += step_cpu_h
            score += random.gauss(up if converging else down, 0.04 if arm == "fast" else 0.03)
            score = max(0.0, min(1.0, score))
            metrics = {
                "step": step,
                "arm": arm,
                "cpu_hours": spent,
                "cpus_in_use": in_use,
                "sim_score": score,
            }
            iteration = step
            reported_score = score
            if bad_score:
                # The score and the goal metric as text in every report.
                # clean_report() leaves both alone — a score may legitimately
                # be a dict for richer policies — so nothing is dropped and no
                # report warning fires: the controller simply never gets a
                # number.  Without _check_goals() reporting it, the campaign
                # spends its whole budget and stops, saying nothing about why.
                metrics = {**metrics, "sim_score": "high"}
                reported_score = "high"  # not `score`: the sim keeps using that
            if bad_reports:
                label, metrics, iteration = _corrupt_report(metrics, step)
                logging.info("[%s] step %d reports %s", arm, step, label)
            await reporter.emit(score=reported_score, metrics=metrics, iteration=iteration)

    sim.__name__ = sim.__qualname__ = f"{arm}_sim"
    return sim


# Quick simulation — 6 steps, ~70 % convergence rate.
fast_sim = make_sim("fast", steps=6, step_cpu_h=FAST_STEP_CPU_H, p_converge=0.70, cpus=FAST_CPUS)
# Careful simulation — 10 steps, ~90 % convergence rate.  Bandit should prefer this arm.
precise_sim = make_sim(
    "precise", steps=10, step_cpu_h=PRECISE_STEP_CPU_H, p_converge=0.90, cpus=PRECISE_CPUS
)
# --overspend: a precise_sim that runs 3x longer and ignores its spending limit.
runaway_sim = make_sim(
    "precise",
    steps=30,
    step_cpu_h=PRECISE_STEP_CPU_H,
    p_converge=0.90,
    cpus=PRECISE_CPUS,
    respect_limit=False,
)
# --bad-reports: a fast_sim whose reports have one wrong field per step.
sloppy_sim = make_sim(
    "fast", steps=8, step_cpu_h=FAST_STEP_CPU_H, p_converge=0.70, cpus=FAST_CPUS, bad_reports=True
)
# --bad-score: both arms report the goal metric as text every time, so no
# workflow can ever satisfy the goal.  Breaking one arm would prove nothing:
# the other still reports a number and the goal is reached.
mute_sim = make_sim(
    "fast", steps=6, step_cpu_h=FAST_STEP_CPU_H, p_converge=0.70, cpus=FAST_CPUS, bad_score=True
)
mute_precise_sim = make_sim(
    "precise",
    steps=10,
    step_cpu_h=PRECISE_STEP_CPU_H,
    p_converge=0.90,
    cpus=PRECISE_CPUS,
    bad_score=True,
)
# --overcpu: a precise_sim that uses twice the CPUs AuCaM gives it.
greedy_sim = make_sim(
    "precise",
    steps=10,
    step_cpu_h=PRECISE_STEP_CPU_H,
    p_converge=0.90,
    cpus=PRECISE_CPUS,
    overuse_cpus=True,
)


async def analysis(flow, reporter: WorkflowReporter) -> None:
    """Post-processing step — triggered by WorkflowDependency after each successful sim."""

    @flow.function_task(backend="local")
    async def analyse() -> None:
        await asyncio.sleep(ANALYSIS_S)

    await analyse()
    await reporter.emit(score=1.0, metrics={"status": "ok", "cpu_hours": ANALYSIS_CPU_H})


# ── Controller ─────────────────────────────────────────────────────────────────


# --refine: a workflow type that is not in the spec.  Where it starts is known
# only once a sim has finished, so the controller makes it while the campaign
# runs and adds it with PolicyResult.add_workflows.
def refine_config(name: str, start: float) -> WorkflowConfig:
    """A workflow type that continues from a sim's final score, ``start``."""
    return WorkflowConfig(
        name=name,
        workflow=make_sim(
            name, steps=REFINE_STEPS, step_cpu_h=REFINE_STEP_CPU_H, p_converge=0.90, start=start
        ),
        launch_on_start=True,  # its first request comes with it
        cancel_grace_s=2.0,
        spending_limit={"cpu_hours": round(1.25 * REFINE_STEPS * REFINE_STEP_CPU_H, 6)},
        resources={"cpus": 1},
    )


class ShowcaseController(CampaignController):
    """Showcase controller — every CampaignController hook demonstrated.

    fast_sim  : kept queued by a LaunchRule in rules= (declarative).
    precise_sim: launched by decide() with dynamic priority (imperative).
    Both sims : cancelled by CancelRule when score drops below threshold.
    Campaign  : terminates after goal_n analyses OR on a perfect score, once the
                Goal in goals() is met too (a sim scored at least 0.7).
    refine_N  : with refine=True, added while the campaign runs, one for each sim
                that beats the best score so far.  Then only a perfect score ends
                the campaign.
    """

    def __init__(
        self, goal_analyses: int = 4, cancel_threshold: float = 0.3, refine: bool = False
    ) -> None:
        super().__init__(
            # LaunchRule inside rules= is the explicit form of the launch= shorthand.
            # fast_sim is kept to exactly one queued request by the rule engine.
            # precise_sim is launched imperatively in decide() to show priority control.
            rules=[
                LaunchRule("fast_sim"),
                # A rule reads what the workflow sent, so it must check the
                # score is a number: `r.score < threshold` on a string raises,
                # and a raising rule costs the whole rule set its decisions
                # for that cycle (AuCaM's fallback re-runs these same rules).
                CancelRule("fast_sim", when=lambda r: _below(r.score, cancel_threshold)),
                CancelRule("precise_sim", when=lambda r: _below(r.score, cancel_threshold)),
            ],
            goal_type="analysis",
            goal_n=goal_analyses,
        )
        self._best: float | None = None
        self._cancel_threshold = cancel_threshold
        self._refine = refine
        self._to_add: list[WorkflowConfig] = []  # made in on_complete(), added in decide()
        self._n_added = 0

    # ── observe: augment the snapshot passed to decide() ─────────────────────

    def observe(self, queue_snapshot, budget, running=None, **kwargs) -> dict:
        """Inject a custom field so decide() doesn't recompute it."""
        obs = super().observe(queue_snapshot, budget, running, **kwargs)
        total = sum(
            self.completed.get(t, 0) + self.cancelled.get(t, 0) for t in ("fast_sim", "precise_sim")
        )
        cancelled = sum(self.cancelled.get(t, 0) for t in ("fast_sim", "precise_sim"))
        obs["cancel_rate"] = cancelled / max(1, total)
        return obs

    # ── decide: custom launch logic + full PolicyResult fields ───────────────

    def decide(self, obs: dict) -> PolicyResult:
        """Delegate cancel/LaunchRule to _apply_rules; manage precise_sim manually."""
        base = self._apply_rules(self._rules, obs)
        q = obs["queue_snapshot"]

        # Keep one precise_sim queued; promote to HIGH when scores are trending up,
        # but not a type that mostly gets cancelled: HIGH goes before all other work.
        extra: list[LaunchRequest] = []
        does_well = self.completed.get("precise_sim", 0) >= self.cancelled.get("precise_sim", 0)
        if not self.is_goal_reached() and q.by_type.get("precise_sim", 0) == 0:
            priority = (
                LaunchPriority.HIGH
                if self._best is not None and self._best > 0.7 and does_well
                else LaunchPriority.NORMAL
            )
            extra.append(LaunchRequest.make("precise_sim", priority=priority))

        # High cancel rate: drop queued fast_sims to reclaim slots for analysis.
        cancel_queued = {"fast_sim": 2} if obs["cancel_rate"] > 0.6 else None

        # --refine: new workflow types join the running campaign here.
        to_add, self._to_add = self._to_add, []

        return PolicyResult(
            decisions=base.decisions,
            launch_requests=base.launch_requests + extra,
            terminate=base.terminate,
            cancel_queued=cancel_queued,
            add_workflows=to_add,
        )

    # ── is_goal_reached: custom early-stop on top of the default counter ─────

    def is_goal_reached(self) -> bool:
        """Also stop when a perfect score is found, regardless of analysis count."""
        if self._best is not None and self._best >= 0.99:
            return True
        if self._refine:
            return False
        return super().is_goal_reached()

    # ── goals: targets AuCaM checks every policy cycle ───────────────────────

    def goals(self) -> list[Goal]:
        # One more goal beside is_goal_reached(): the campaign waits for both.
        # sim_score: analyses report score 1.0, so the goal names the sims' metric.
        return [Goal(name="quality", metric="sim_score", threshold=0.7, direction="maximize")]

    # ── on_complete: accumulate domain state after each workflow exits ────────

    def on_complete(self, result: WorkflowResult) -> None:
        super().on_complete(result)  # keeps completed/cancelled/failed counters accurate
        # Best simulation score (analysis runs always report 1.0).
        refined = result.workflow_type.startswith("refine_")
        is_sim = refined or result.workflow_type in ("fast_sim", "precise_sim")
        # A score is whatever the workflow sent: a controller must check it is
        # a number before comparing it, or a workflow reporting text takes the
        # controller down with it (AuCaM catches that and counts it as
        # controller_errors, but the controller then steers nothing).  Try it
        # with --bad-score: AuCaM reports the goal as having no data instead.
        if is_sim and result.returncode == 0:
            score = result.final_score
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                if self._best is None or score > self._best:
                    self._best = float(score)
                    if self._refine and not refined and 0.7 <= score < 0.99:
                        self._n_added += 1
                        name = f"refine_{self._n_added}"
                        logging.info(
                            "[controller] %s reached %.2f: adding workflow type %s",
                            result.workflow_type,
                            score,
                            name,
                        )
                        self._to_add.append(refine_config(name, float(score)))

    # ── get_summary: returned in CampaignOutcome.summary ─────────────────────

    def get_summary(self) -> dict:
        sims_done = sum(self.completed.get(t, 0) for t in ("fast_sim", "precise_sim"))
        sims_cancelled = sum(self.cancelled.get(t, 0) for t in ("fast_sim", "precise_sim"))
        return {
            # Only runs that completed: a cancelled workflow reports its score
            # before it is cancelled, so AuCaM's goal can be met by a score
            # that never appears here.  --overspend shows it: every
            # precise_sim is cancelled at its limit, the goal is reached from
            # what they reported, and this stays at the best fast_sim.
            "best_completed_score": self._best,
            "analyses_done": self.completed.get("analysis", 0),
            "types_added": self._n_added,
            "sims_done": sims_done,
            "sims_cancelled": sims_cancelled,
            "cancel_rate": sims_cancelled / max(1, sims_done + sims_cancelled),
        }


# ── Campaign spec ──────────────────────────────────────────────────────────────


def build_spec(
    name: str,
    *,
    summary_path: str | None = None,
    goal_analyses: int = 4,
    max_concurrent: int = 4,
    cancel_threshold: float = 0.3,
    policy=None,
    overspend: bool = False,
    overcpu: bool = False,
    badreports: bool = False,
    badscore: bool = False,
    analysis_threshold: float | None = None,
    refine: bool = False,
) -> CampaignSpec:
    """Wire workflows, dependencies, controller, budget, and policy into one spec."""

    def _dep(r: WorkflowResult) -> bool:
        if r.returncode != 0:
            return False
        return analysis_threshold is None or (r.final_score or 0.0) >= analysis_threshold

    return CampaignSpec(
        name=name,
        budget=CampaignBudget(
            max_concurrent_workflows=max_concurrent,
            max_concurrency_per_workflow=2,
            # The CPUs the demo may use at once; a sim starts only if its CPUs
            # (fast_sim 1, precise_sim 2) fit what is free.
            spending={"cpu_hours": 0.05},  # per-campaign spending cap
        ),
        controller=ShowcaseController(
            goal_analyses=goal_analyses, cancel_threshold=cancel_threshold, refine=refine
        ),
        workflows=[
            # spending_limit: the starting limit per workflow (fast_sim 1.5x its
            #   expected cost, precise_sim 1.25x); once 3 have finished, AuCaM
            #   gives each its learned cost + 25 %.  AuCaM holds the limit against
            #   the campaign while the workflow runs, passes it to the workflow,
            #   and cancels the workflow if it spends more.
            # resources: the CPUs it may use at once, passed in
            #   context["resources"]; AuCaM then learns them from the cpus_in_use
            #   its runs report.  The sims report cpu_hours; a workflow that reports
            #   nothing is charged its CPUs × run time.
            WorkflowConfig(
                name="fast_sim",
                workflow=mute_sim if badscore else sloppy_sim if badreports else fast_sim,
                launch_on_start=True,
                stale_timeout_s=30.0,
                cancel_grace_s=2.0,  # it stops on CANCEL; AuCaM waits up to 2 s
                spending_limit={"cpu_hours": round(9 * FAST_STEP_CPU_H, 6)},
                resources={"cpus": FAST_CPUS},
            ),
            WorkflowConfig(
                name="precise_sim",
                workflow=(
                    mute_precise_sim
                    if badscore
                    else runaway_sim
                    if overspend
                    else greedy_sim
                    if overcpu
                    else precise_sim
                ),
                launch_on_start=True,
                stale_timeout_s=60.0,
                cancel_grace_s=2.0,
                spending_limit={"cpu_hours": round(12.5 * PRECISE_STEP_CPU_H, 6)},
                resources={"cpus": PRECISE_CPUS},
            ),
            WorkflowConfig(
                name="analysis",
                workflow=analysis,
                backends=["local"],  # checked before the campaign starts
                launch_on_start=False,  # only triggered by dependency below
                spending_limit={"cpu_hours": 2 * ANALYSIS_CPU_H},
                resources={"cpus": 1},
            ),
        ],
        dependencies=[
            # Each successful sim triggers an analysis — with --policy learn,
            # only one whose final score reaches analysis_threshold, so a sim
            # given too little budget to converge does not count toward the goal.
            WorkflowDependency(source="fast_sim", target="analysis", condition=_dep),
            WorkflowDependency(source="precise_sim", target="analysis", condition=_dep),
        ],
        scheduling_policy=policy,  # None → new BanditSchedulingPolicy per campaign
        policy_interval_s=0.5,
        shutdown_timeout_s=10.0,
        max_consecutive_failures=3,
        summary_path=summary_path,
    )


# ── Running the campaign ───────────────────────────────────────────────────────


async def create_engine(missing_backend: bool = False) -> WorkflowEngine:
    """The engine, with the backends the workflows use; the first is the default.

    On a cluster, "compute" would be a DragonExecutionBackend(name="compute").
    """
    backends = [await ConcurrentExecutionBackend(name="compute")]
    if not missing_backend:
        backends.append(await ConcurrentExecutionBackend(name="local"))
    return await WorkflowEngine.create(backend=backends)


async def run(args: argparse.Namespace) -> None:
    """Run a single campaign, then print the summary."""
    policy = make_policy(args.policy)
    spec = build_spec(
        "demo",
        summary_path=args.summary or None,
        goal_analyses=args.goal_analyses,
        max_concurrent=args.max_concurrent,
        cancel_threshold=0.3,
        policy=policy,
        overspend=args.overspend,
        overcpu=args.overcpu,
        badreports=args.bad_reports,
        badscore=args.bad_score,
        # learn: an analysis only for a sim that reached 0.75, so how much a sim
        # is given matters for reaching the goal.
        analysis_threshold=0.75 if args.policy == "learn" else None,
        refine=args.refine,
    )

    t0 = time.monotonic()
    flow = await create_engine(args.missing_backend)
    try:
        outcome = await CampaignManager(flow).run(spec)  # returns when the campaign ends
    except ValueError as exc:  # the engine lacks a backend that a workflow names
        sys.exit(f"The campaign did not start: {exc}")
    finally:
        await flow.shutdown()

    s = outcome.summary  # the controller's get_summary()
    logging.info(
        "done (%s) — best=%.3f  analyses=%d  cancel_rate=%.0f%%",
        outcome.exit_reason,
        s.get("best_completed_score") or 0.0,
        s.get("analyses_done") or 0,
        (s.get("cancel_rate") or 0.0) * 100,
    )
    logging.info(
        "spent %.4f cpu_hours; workflows cancelled for exceeding their own limit: %d",
        outcome.spent.get("cpu_hours", 0.0),
        outcome.budget_cancels,
    )
    if isinstance(policy, BanditSchedulingPolicy):
        logging.info("arm stats: %s", policy.arm_stats())

    print(f"\nElapsed: {time.monotonic() - t0:.1f}s", flush=True)


# ── CLI ────────────────────────────────────────────────────────────────────────


def main() -> None:
    p = argparse.ArgumentParser(
        description="AuCaM demo — all capabilities in one file",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--goal-analyses",
        type=int,
        default=4,
        help="analyses needed before the campaign terminates",
    )
    p.add_argument("--max-concurrent", type=int, default=4, help="max concurrent workflows")
    p.add_argument(
        "--policy",
        choices=["bandit", "science", "fifo", "bandit_tight", "custom", "learn", "adr", "llm"],
        default="bandit",
        help="scheduling policy (see scheduler.py)",
    )
    p.add_argument(
        "--overspend",
        action="store_true",
        help="precise_sim ignores its spending limit; AuCaM cancels it once it overspends",
    )
    p.add_argument(
        "--overcpu",
        action="store_true",
        help="precise_sim uses twice its CPUs; AuCaM tolerates that and charges it as usual",
    )
    p.add_argument(
        "--missing-backend",
        action="store_true",
        help="create the engine without the backend that analysis names; AuCaM refuses "
        "the campaign before anything starts",
    )
    p.add_argument(
        "--refine",
        action="store_true",
        help="a sim with a good score makes the controller add a new workflow type that "
        "continues from it; the campaign ends when one reaches 0.99",
    )
    p.add_argument(
        "--bad-reports",
        action="store_true",
        help="fast_sim reports one malformed field per step; AuCaM cleans each one "
        "with a [REPORT] warning and the campaign still finishes",
    )
    p.add_argument(
        "--bad-score",
        action="store_true",
        help="both sims report the goal metric as text, so the goal can never be "
        "reached; AuCaM reports it as a goal without data instead of running on silently",
    )
    p.add_argument(
        "--summary",
        default=".",
        help="where to write the campaign summary: a directory, a file, or '' to skip "
        "(a log line can be lost; the file cannot)",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
