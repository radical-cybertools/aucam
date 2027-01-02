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
    amounts = {"spending_limit": {"cpu_hours": 1.0}, "resources": {"cpus": 1}}
    return WorkflowConfig(name=name, workflow=_quick, **{**amounts, **kw})


def _budget(**kw) -> CampaignBudget:
    args = {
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
        {"cancel_grace_s": float("inf")},
        {"reserve_after_s": -1.0},
        {"reserve_after_s": "soon"},
        {"max_queue_depth": 0},
        {"decide_timeout_s": 0},
        {"min_cost_samples": 0},
        {"min_cost_samples": -1},
        {"max_consecutive_failures": 0},
        {"idle_exit_s": -1.0},
        {"idle_exit_s": float("nan")},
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
        {"pause_timeout_s": 0},
        {"pause_timeout_s": float("nan")},
    ],
)
def test_bad_workflow_values_are_rejected(kw) -> None:
    with pytest.raises(ValueError):
        _wf("a", **kw)


@pytest.mark.parametrize(
    "kw",
    [
        {"spending_limit": {"cpu_hours": float("inf")}},
        {"cost_rate": {"cpu_hours": float("nan")}},
        {"cost_rate": {"cpu_hours": float("inf")}},
        {"resources": {"cpus": -1}},
        {"resources": {"gpus": float("nan")}},
        {"budget_floor": {"cpu_hours": -0.5}},
        {"budget_floor": {"cpu_hours": float("nan")}},
    ],
)
def test_bad_amounts_are_rejected_and_named(kw) -> None:
    (field, amounts), *_ = kw.items()
    with pytest.raises(ValueError, match=rf"{field}\['{next(iter(amounts))}'\]"):
        _wf("a", **kw)


def _chain(*pairs: str) -> list[WorkflowDependency]:
    return [WorkflowDependency(source=p[0], target=p[1]) for p in pairs]


def test_types_that_only_wait_for_each_other_are_rejected() -> None:
    abc = [_wf("a"), _wf("b"), _wf("c")]
    with pytest.raises(ValueError, match="'b', 'c'"):
        _spec(workflows=abc, dependencies=_chain("bc", "cb"))
    with pytest.raises(ValueError, match="'a'"):
        _spec(workflows=abc, dependencies=_chain("aa"))


def test_a_cycle_that_something_starts_is_accepted() -> None:
    """Any one source unlocks a type, so a -> b, b <-> c runs."""
    _spec(workflows=[_wf("a"), _wf("b"), _wf("c")], dependencies=_chain("ab", "bc", "cb"))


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


# ---------------------------------------------------------------------------
# Resource amounts that no charge rate comes from
# ---------------------------------------------------------------------------


def _with_resources(resources: dict) -> WorkflowConfig:
    """A config declaring exactly these resources (_wf fixes its own)."""
    return WorkflowConfig(
        name="sim",
        workflow=_quick,
        spending_limit={"cpu_hours": 1.0},
        resources=resources,
    )


def test_a_resource_key_that_cannot_be_charged_is_named(caplog) -> None:
    """A rate is derived from cpus and gpus; anything else is worth a word.

    `resources={"llm_tokens": 2000}` reads as a budget declaration and is not
    one -- the rate comes back empty, and a type that reports no spending of its
    own is then set aside as unchargeable, with nothing pointing at the key.
    """
    with caplog.at_level("WARNING", logger="aucam.spec"):
        _with_resources({"cpus": 2, "llm_tokens": 2000})
    assert "llm_tokens" in caplog.text
    assert "cost_rate" in caplog.text, "the warning should say how to price it"
    assert "cpus" in caplog.text and "gpus" in caplog.text


def test_several_unchargeable_keys_are_all_named(caplog) -> None:
    with caplog.at_level("WARNING", logger="aucam.spec"):
        _with_resources({"nodes": 1, "memory_gb": 8})
    assert "memory_gb" in caplog.text and "nodes" in caplog.text


def test_cpus_and_gpus_alone_say_nothing(caplog) -> None:
    """The ordinary declaration must stay silent, or the warning is noise."""
    with caplog.at_level("WARNING", logger="aucam.spec"):
        _with_resources({"cpus": 4, "gpus": 1})
        _with_resources({})
    assert caplog.text == ""


def test_an_unchargeable_key_is_accepted_and_reaches_the_workflow() -> None:
    """It is a warning, not a refusal.

    resources travels to the workflow in context["resources"], so a key AuCaM
    cannot price can still be how a campaign tells its own code something.
    """
    wfc = _with_resources({"cpus": 2, "nodes": 1})
    assert wfc.resources == {"cpus": 2, "nodes": 1}


def test_the_rate_ignores_what_it_cannot_charge() -> None:
    """The warning changes nothing about what is charged."""
    from aucam._campaign_support import _charge_rate

    assert _charge_rate({"cpus": 2, "llm_tokens": 2000}, {}) == {"cpu_hours": 2.0}
    assert _charge_rate({"llm_tokens": 2000}, {}) == {}


def test_the_validator_and_the_derivation_read_one_mapping() -> None:
    """Whatever a rate is derived from is what the validator accepts.

    The two drifting apart is the defect this pair of changes exists to stop, so
    the test is on the mapping rather than on a repeated list of names.
    """
    from aucam._campaign_support import _charge_rate
    from aucam.types import CHARGEABLE_RESOURCES

    for res, dim in CHARGEABLE_RESOURCES.items():
        assert _charge_rate({res: 3}, {}) == {dim: 3.0}, f"{res} should price as {dim}"
