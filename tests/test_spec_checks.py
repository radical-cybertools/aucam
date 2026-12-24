"""Spec checks and unknown workflow types (C4, M7).

A launch request for a type the campaign does not have used to be held as
if waiting for a dependency, forever, which kept the campaign from going
idle.  Names and numbers in the spec are now checked when it is built.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowDependency,
)
from tests.engine import run_campaign


async def _quick(flow) -> None:
    await asyncio.sleep(0.05)


def _wf(name: str, **kw) -> WorkflowConfig:
    return WorkflowConfig(
        name=name, workflow=_quick, spending_limit={"cpu_hours": 1.0}, resources={"cpus": 1}, **kw
    )


def _budget(**kw) -> CampaignBudget:
    args = {
        "capacity": {"cpus": 8},
        "max_concurrent_workflows": 2,
        "max_concurrency_per_workflow": 2,
    }
    return CampaignBudget(**{**args, **kw})


def _spec(**kw) -> CampaignSpec:
    args = {
        "name": "checks",
        "budget": _budget(),
        "controller": CampaignController(),
        "workflows": [_wf("a")],
    }
    return CampaignSpec(**{**args, **kw})


# ── unknown workflow types ──────────────────────────────────────────────────


class AsksForTypo(CampaignController):
    sent = False

    def decide(self, obs) -> PolicyResult:
        if not self.sent:
            self.sent = True
            return PolicyResult(launch_requests=[LaunchRequest.make("simm")])
        return PolicyResult()


def test_unknown_workflow_type_is_dropped_and_campaign_goes_idle(caplog) -> None:
    spec = _spec(
        controller=AsksForTypo(),
        workflows=[_wf("sim", launch_on_start=False)],
        policy_interval_s=0.05,
        idle_exit_s=0.5,
        shutdown_timeout_s=5.0,
    )
    start = time.monotonic()
    with caplog.at_level("INFO", logger="aucam.campaign"):
        outcome = asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))
    assert outcome.exit_reason == "campaign_idle"
    assert time.monotonic() - start < 15
    assert "unknown workflow type 'simm' dropped" in caplog.text
    assert "unknown_dropped=1" in caplog.text


# ── names ───────────────────────────────────────────────────────────────────


def test_duplicate_workflow_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        _spec(workflows=[_wf("a"), _wf("a")])


@pytest.mark.parametrize(("source", "target"), [("a", "nope"), ("nope", "a")])
def test_dependency_on_an_unknown_workflow_is_rejected(source, target) -> None:
    with pytest.raises(ValueError, match="unknown workflow"):
        _spec(dependencies=[WorkflowDependency(source=source, target=target)])


# ── numbers ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kw",
    [
        {"max_concurrent_workflows": 0},
        {"max_concurrency_per_workflow": -1},
        {"max_concurrent_workflows": 1.5},
        {"spending": {"cpu_hours": -1.0}},
        {"spending": {"cpu_hours": float("nan")}},
        {"spending": {"cpu_hours": "10"}},
    ],
)
def test_bad_budget_values_are_rejected(kw) -> None:
    with pytest.raises(ValueError):
        _budget(**kw)


@pytest.mark.parametrize(
    "kw",
    [
        {"policy_interval_s": 0},
        {"policy_interval_s": -5.0},
        {"shutdown_timeout_s": -1.0},
        {"age_threshold_s": -1.0},
        {"reserve_after_s": -1.0},
        {"reserve_after_s": "soon"},
        {"cancel_grace_s": float("inf")},
        {"max_queue_depth": 0},
        {"decide_timeout_s": 0},
        {"min_cost_samples": 0},
        {"min_cost_samples": -1},
        {"max_consecutive_failures": 0},
        {"idle_exit_s": -1.0},
    ],
)
def test_bad_spec_values_are_rejected(kw) -> None:
    with pytest.raises(ValueError):
        _spec(**kw)


@pytest.mark.parametrize(
    "kw",
    [
        {"max_running": 0},
        {"max_running": -2},
        {"max_wall_time_s": 0},
        {"max_wall_time_s": -1.0},
        {"max_wall_time_s": float("nan")},
        {"stale_timeout_s": 0},
        {"max_start_wait_s": 0},
        {"max_start_wait_s": float("inf")},
        {"cancel_grace_s": -1.0},
    ],
)
def test_bad_workflow_values_are_rejected(kw) -> None:
    with pytest.raises(ValueError):
        _wf("a", **kw)


def test_good_workflow_values_are_accepted() -> None:
    wfc = _wf(
        "a",
        max_running=2,
        max_wall_time_s=60.0,
        stale_timeout_s=30.0,
        max_start_wait_s=90.0,
        cancel_grace_s=0,
    )
    assert (wfc.max_running, wfc.max_wall_time_s) == (2, 60.0)
    assert (wfc.stale_timeout_s, wfc.max_start_wait_s, wfc.cancel_grace_s) == (30.0, 90.0, 0)


def test_good_values_are_accepted() -> None:
    spec = _spec(
        budget=_budget(spending={"cpu_hours": 0}),
        policy_interval_s=0.01,
        shutdown_timeout_s=0,
        cancel_grace_s=0,
        decide_timeout_s=2.5,
        workflows=[_wf("a"), _wf("b")],
        dependencies=[WorkflowDependency(source="a", target="b")],
    )
    assert spec.policy_interval_s == 0.01
