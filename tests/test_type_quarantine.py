"""A workflow type that is structurally broken is set aside, and the rest of
the campaign carries on.

A bad backend name, a wrong signature or a missing import makes every run of a
type fail immediately.  Launched again each cycle, it would spend the whole
budget achieving nothing: the only backstop, max_consecutive_failures, ends the
whole campaign and is off by default.  A type that fails twice having produced
nothing and cost nothing stops being launched; the campaign goes on without it.
"""

from __future__ import annotations

import asyncio

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowDependency,
    WorkflowReporter,
)
from tests.engine import run_campaign


async def broken(flow, context: dict) -> None:
    """Fails the way a bad backend name or a missing import does: at once."""
    raise RuntimeError("no such backend: 'gpu'")


async def good(flow, reporter: WorkflowReporter, context: dict) -> None:
    await asyncio.sleep(0.02)
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.001})


async def fails_after_reporting(flow, reporter: WorkflowReporter, context: dict) -> None:
    """A failure that did real work first: the science failing, not the type."""
    await reporter.emit(score=0.1, metrics={"cpu_hours": 0.001})
    await asyncio.sleep(0.02)
    raise RuntimeError("the simulation diverged")


class Asker(CampaignController):
    """Keeps asking for the types it is given, as a real controller would."""

    def __init__(self, types: list[str], per_cycle: int = 1, rounds: int = 6, **kw) -> None:
        super().__init__(**kw)
        self.types = types
        self.per_cycle = per_cycle
        self.rounds = rounds  # stop asking eventually, so the campaign can idle
        self.asked = 0
        self.seen_quarantined: list[dict] = []

    def decide(self, obs: dict) -> PolicyResult:
        self.seen_quarantined.append(dict(obs.get("quarantined") or {}))
        running = sum(obs.get("running", {}).values())
        if running >= self.per_cycle or self.asked >= self.rounds:
            return PolicyResult()
        self.asked += 1
        return PolicyResult(
            launch_requests=[LaunchRequest.make(t) for t in self.types],
        )


def _wfc(name, fn, **kw):
    return WorkflowConfig(
        name=name,
        workflow=fn,
        launch_on_start=False,
        spending_limit={"cpu_hours": 0.1},
        resources={"cpus": 1},
        **kw,
    )


def _run(ctl, workflows, *, dependencies=(), max_consecutive_failures=None, idle=0.6):
    spec = CampaignSpec(
        name="q",
        budget=CampaignBudget(
            max_concurrent_workflows=4,
            max_concurrency_per_workflow=4,
            spending={"cpu_hours": 10.0},
        ),
        controller=ctl,
        workflows=list(workflows),
        dependencies=list(dependencies),
        max_consecutive_failures=max_consecutive_failures,
        policy_interval_s=0.01,
        shutdown_timeout_s=5.0,
        idle_exit_s=idle,
    )
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60.0))


def test_a_broken_type_is_set_aside_after_two_runs():
    ctl = Asker(["bad"])
    outcome = _run(ctl, [_wfc("bad", broken), _wfc("ok", good)])
    assert "bad" in outcome.quarantined
    assert "without producing anything" in outcome.quarantined["bad"]
    # Two runs, not one and not the whole budget's worth.
    assert outcome.failed.get("bad") == 2


def test_the_campaign_carries_on_without_it():
    ctl = Asker(["bad", "ok"], per_cycle=2)
    outcome = _run(ctl, [_wfc("bad", broken), _wfc("ok", good)])
    assert "bad" in outcome.quarantined
    assert outcome.completed.get("ok", 0) >= 2, "the working type kept running"
    assert outcome.exit_reason != "consecutive_failures"


def test_the_controller_is_told():
    ctl = Asker(["bad"])
    _run(ctl, [_wfc("bad", broken), _wfc("ok", good)])
    assert any("bad" in seen for seen in ctl.seen_quarantined), (
        "obs['quarantined'] never carried the type, so a controller cannot stop asking"
    )


def test_later_requests_are_dropped_rather_than_queued():
    ctl = Asker(["bad"])
    outcome = _run(ctl, [_wfc("bad", broken), _wfc("ok", good)])
    assert outcome.quarantine_dropped > 0


def test_a_failure_that_produced_something_is_not_structural():
    """A type whose science fails keeps its place: that is a result, not a bug."""
    ctl = Asker(["sad"])
    outcome = _run(ctl, [_wfc("sad", fails_after_reporting), _wfc("ok", good)], idle=0.3)
    assert "sad" not in outcome.quarantined
    assert outcome.failed.get("sad", 0) >= 2


def test_consecutive_failures_does_not_end_the_campaign():
    """The point of setting a type aside is that the campaign survives it."""
    ctl = Asker(["bad", "ok"], per_cycle=2)
    outcome = _run(ctl, [_wfc("bad", broken), _wfc("ok", good)], max_consecutive_failures=2)
    assert "bad" in outcome.quarantined
    assert outcome.exit_reason != "consecutive_failures"


def test_the_campaign_ends_when_the_goal_needs_the_type():
    """Nothing else can reach the goal, so running to the budget is pointless."""
    ctl = Asker(["bad"], rounds=50, goal_type="bad", goal_n=5)
    outcome = _run(ctl, [_wfc("bad", broken), _wfc("ok", good)], idle=5.0)
    assert outcome.exit_reason == "goal_type_quarantined"
    assert not outcome.goal_reached


def test_a_dependent_type_is_reported_as_stranded():
    """Its source is set aside, so it will never be unlocked."""
    ctl = Asker(["bad"])
    outcome = _run(
        ctl,
        [_wfc("bad", broken), _wfc("after", good)],
        dependencies=[WorkflowDependency(source="bad", target="after")],
    )
    assert "bad" in outcome.quarantined
    assert "after" in outcome.stranded
    assert outcome.completed.get("after", 0) == 0


def test_a_dependency_does_not_launch_a_type_that_was_set_aside():
    outcome = _run(
        Asker(["good"], rounds=8),
        [_wfc("good", good), _wfc("broken", broken)],
        dependencies=[WorkflowDependency(source="good", target="broken")],
    )
    assert outcome.completed == {"good": 8}
    assert outcome.failed == {"broken": 2}
    assert outcome.quarantine_dropped >= 5


def test_the_only_type_is_never_set_aside():
    """Setting it aside would leave nothing to run, and AuCaM does not end a
    campaign for failures unless max_consecutive_failures asks it to."""
    ctl = Asker(["bad"], rounds=4)
    outcome = _run(ctl, [_wfc("bad", broken)])
    assert outcome.quarantined == {}
    assert outcome.failed.get("bad") == 4, "it kept running, as it does today"
