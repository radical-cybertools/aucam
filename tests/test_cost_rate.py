"""Charging a workflow that does not report its own spending.

AuCaM charges what the workflow reported, else what the engine's task telemetry
measured, else a declared rate times the run time.  That last one is a fallback
and nothing more: `cost_rate` says the rate directly, in the campaign's own
budget dimensions, and AuCaM takes it as given -- it is never learned, averaged
or corrected.  `resources` is the older spelling of the same idea and still
works, but it can only ever mean cpus and gpus.

With neither, and nothing reported, there is no way to charge the type at all,
so AuCaM says so and sets it aside instead of running it against a budget it
cannot track.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowReporter,
    WorkflowResult,
)
from tests.engine import run_campaign

RUN_S = 0.05


async def silent(flow, reporter: WorkflowReporter, context: dict) -> None:
    """Finishes cleanly and says nothing about what it spent."""
    await asyncio.sleep(RUN_S)


async def scores_only(flow, reporter: WorkflowReporter, context: dict) -> None:
    """Reports progress but no spending -- the common real case."""
    await asyncio.sleep(RUN_S)
    await reporter.emit(score=1.0)


async def reports_spend(flow, reporter: WorkflowReporter, context: dict) -> None:
    await asyncio.sleep(RUN_S)
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.00031})


class Once(CampaignController):
    """Launches n of each named type, once, then waits to be told to stop."""

    def __init__(self, types: list[str], n: int = 1, rounds: int = 400, **kw) -> None:
        super().__init__(**kw)
        self.types, self.n, self.left = types, n, rounds
        self.sent = False

    def decide(self, obs: dict) -> PolicyResult:
        self.left -= 1
        if self.is_goal_reached() or self.left <= 0:
            return PolicyResult(terminate=True)
        reqs = []
        if not self.sent:
            reqs = [LaunchRequest.make(t) for t in self.types for _ in range(self.n)]
            self.sent = True
        return PolicyResult(launch_requests=reqs)


class Serial(CampaignController):
    """Keeps at most one workflow of each type in flight, up to n each.

    Quarantine stops a type being *launched*; it cannot retract runs already in
    flight.  So a test that wants to see it bite has to let the first run finish
    before the next is asked for.
    """

    def __init__(self, types: list[str], n: int = 2, rounds: int = 400, **kw) -> None:
        super().__init__(**kw)
        self.types, self.n, self.left = types, n, rounds
        self.asked = dict.fromkeys(types, 0)

    def decide(self, obs: dict) -> PolicyResult:
        self.left -= 1
        # Not "every ask made": a quarantined type's asks are dropped at once,
        # which would end the campaign while a healthy type was mid-run.
        if self.left <= 0 or self.is_goal_reached():
            return PolicyResult(terminate=True)
        running = obs.get("running", {})
        reqs = []
        for t in self.types:
            if self.asked[t] < self.n and not running.get(t):
                self.asked[t] += 1
                reqs.append(LaunchRequest.make(t))
        return PolicyResult(launch_requests=reqs)


def _spec(workflows, ctl, *, spending=None):
    return CampaignSpec(
        name="charge",
        budget=CampaignBudget(
            max_concurrent_workflows=4,
            max_concurrency_per_workflow=4,
            spending={"cpu_hours": 5.0} if spending is None else spending,
        ),
        controller=ctl,
        workflows=workflows,
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
        idle_exit_s=1.0,
    )


def _run(spec):
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60.0))


def _wfc(name, workflow=silent, **kw):
    kw.setdefault("spending_limit", {"cpu_hours": 0.5})
    return WorkflowConfig(name=name, workflow=workflow, launch_on_start=False, **kw)


# --------------------------------------------------------------- cost_rate


def test_cost_rate_charges_the_rate_times_the_run_time():
    got: list[WorkflowResult] = []
    wfc = _wfc("w", cost_rate={"cpu_hours": 12.0}, on_completion=got.append)
    out = _run(_spec([wfc, _wfc("other")], Once(["w"], goal_type="w", goal_n=1)))
    assert out.completed.get("w") == 1
    assert len(got) == 1
    r = got[0]
    assert r.spent["cpu_hours"] == pytest.approx(12.0 * r.wall_time_s / 3600.0, rel=0.02)


def test_cost_rate_can_name_a_dimension_resources_never_could():
    """resources only ever meant cpus and gpus.  A campaign budgeted in node
    hours, or anything else, can now say so."""
    got: list[WorkflowResult] = []
    wfc = _wfc(
        "w",
        spending_limit={"node_hours": 0.5},
        cost_rate={"node_hours": 2.0},
        on_completion=got.append,
    )
    out = _run(
        _spec(
            [wfc, _wfc("other")],
            Once(["w"], goal_type="w", goal_n=1),
            spending={"node_hours": 5.0},
        )
    )
    assert out.completed.get("w") == 1
    assert got[0].spent["node_hours"] == pytest.approx(2.0 * got[0].wall_time_s / 3600.0, rel=0.02)
    assert out.spent.get("node_hours", 0) > 0


def test_cost_rate_wins_over_resources():
    got: list[WorkflowResult] = []
    wfc = _wfc(
        "w", resources={"cpus": 100.0}, cost_rate={"cpu_hours": 3.0}, on_completion=got.append
    )
    _run(_spec([wfc, _wfc("other")], Once(["w"], goal_type="w", goal_n=1)))
    r = got[0]
    assert r.spent["cpu_hours"] == pytest.approx(3.0 * r.wall_time_s / 3600.0, rel=0.02)


def test_resources_still_charges_when_there_is_no_cost_rate():
    """The older spelling is unchanged: cpus -> cpu_hours at one per cpu."""
    got: list[WorkflowResult] = []
    wfc = _wfc("w", resources={"cpus": 8.0}, on_completion=got.append)
    _run(_spec([wfc, _wfc("other")], Once(["w"], goal_type="w", goal_n=1)))
    r = got[0]
    assert r.spent["cpu_hours"] == pytest.approx(8.0 * r.wall_time_s / 3600.0, rel=0.02)


def test_what_the_workflow_reports_still_wins_over_the_rate():
    got: list[WorkflowResult] = []
    wfc = _wfc("w", workflow=reports_spend, cost_rate={"cpu_hours": 99.0}, on_completion=got.append)
    _run(_spec([wfc, _wfc("other")], Once(["w"], goal_type="w", goal_n=1)))
    assert got[0].spent["cpu_hours"] == pytest.approx(0.00031)


def test_resources_is_no_longer_required():
    _wfc("w")  # neither resources nor cost_rate: accepted


def test_a_bad_cost_rate_is_rejected():
    with pytest.raises(ValueError, match="wall_hours"):
        _wfc("w", cost_rate={"wall_hours": 1.0})
    with pytest.raises(ValueError, match="cost per hour"):
        _wfc("w", cost_rate={"cpu_hours": -1.0})


def test_a_type_with_no_way_to_be_charged_is_warned_about_up_front(caplog):
    with caplog.at_level(logging.WARNING, logger="aucam.campaign"):
        _spec([_wfc("w")], Once(["w"]))
    assert any("no amount a charge rate comes from" in r.getMessage() for r in caplog.records)


def test_resources_no_rate_comes_from_is_still_warned_about_up_front(caplog):
    """A non-empty resources is not the same as a chargeable one.

    {"llm_tokens": 2000} reads as a declaration and yields no rate, so the type
    is as unchargeable as one declaring nothing -- and has to be said to be.
    """
    with caplog.at_level(logging.WARNING, logger="aucam.campaign"):
        _spec([_wfc("w", resources={"llm_tokens": 2000})], Once(["w"]))
    assert any("no amount a charge rate comes from" in r.getMessage() for r in caplog.records)


def test_a_zero_amount_is_warned_about_up_front(caplog):
    """resources={"cpus": 0} declares an allocation of nothing: no rate either."""
    with caplog.at_level(logging.WARNING, logger="aucam.campaign"):
        _spec([_wfc("w", resources={"cpus": 0})], Once(["w"]))
    assert any("no amount a charge rate comes from" in r.getMessage() for r in caplog.records)


def test_a_chargeable_type_is_not_warned_about(caplog):
    """The warning must stay off for the ordinary declaration."""
    with caplog.at_level(logging.WARNING, logger="aucam.campaign"):
        _spec([_wfc("w", resources={"cpus": 2})], Once(["w"]))
        _spec([_wfc("x", cost_rate={"cpu_hours": 4.0})], Once(["x"]))
    assert not any("no amount a charge rate comes from" in r.getMessage() for r in caplog.records)


# ----------------------------------------------------------- unchargeable


def test_an_unchargeable_completion_sets_the_type_aside():
    """It finished cleanly, said nothing about its spending, and declared no
    rate.  Charging it is impossible, so it stops being launched."""
    ctl = Serial(["mystery", "ok"], n=3, goal_type="ok", goal_n=3)
    out = _run(
        _spec(
            [_wfc("mystery", workflow=scores_only), _wfc("ok", workflow=reports_spend)],
            ctl,
        )
    )
    assert "mystery" in out.quarantined
    assert "cannot charge it" in out.quarantined["mystery"]
    assert out.completed.get("mystery") == 1, "set aside after the first completion"
    assert out.quarantine_dropped >= 1, "the controller kept asking; AuCaM dropped them"
    assert "ok" not in out.quarantined
    assert out.completed.get("ok") == 3, "the type that reports keeps running"


def test_a_type_that_reports_its_spending_is_left_alone():
    ctl = Once(["ok"], n=3, goal_type="ok", goal_n=3)
    out = _run(_spec([_wfc("ok", workflow=reports_spend), _wfc("other")], ctl))
    assert out.quarantined == {}
    assert out.completed.get("ok") == 3


def test_a_declared_rate_is_enough_to_keep_it_running():
    ctl = Once(["w"], n=3, goal_type="w", goal_n=3)
    out = _run(
        _spec([_wfc("w", workflow=scores_only, cost_rate={"cpu_hours": 1.0}), _wfc("o")], ctl)
    )
    assert out.quarantined == {}
    assert out.completed.get("w") == 3


def test_nothing_is_set_aside_when_the_campaign_limits_no_spending():
    """With no spending limits there is no budget to track, so an uncharged
    workflow costs the campaign nothing it was counting."""
    ctl = Once(["mystery"], n=2, goal_type="mystery", goal_n=2)
    out = _run(_spec([_wfc("mystery", workflow=scores_only)], ctl, spending={}))
    assert out.quarantined == {}
    assert out.completed.get("mystery") == 2


def test_the_only_type_left_is_not_set_aside_but_is_complained_about(caplog):
    """Setting it aside would leave nothing to run, so the campaign carries on
    with a spend figure that does not account for it -- loudly."""
    ctl = Once(["mystery"], n=2, goal_type="mystery", goal_n=2)
    with caplog.at_level(logging.ERROR, logger="aucam.campaign"):
        out = _run(_spec([_wfc("mystery", workflow=scores_only)], ctl))
    assert out.quarantined == {}
    assert out.completed.get("mystery") == 2
    assert any("will not account for it" in r.getMessage() for r in caplog.records)
