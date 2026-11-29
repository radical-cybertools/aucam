"""Finishing a workflow must survive errors in user hooks and in AuCaM itself (C3).

_on_done is a done-callback: an exception used to skip every step after it,
so a raising controller.on_complete() skipped dependency triggers, and an
error before the ledger update left the run's limit held for good.
"""

from __future__ import annotations

import asyncio

from src.aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowDependency,
)
from src.aucam.campaign import _CampaignInstance
from src.aucam.scheduler import FIFOSchedulingPolicy


async def _quick() -> None:
    await asyncio.sleep(0.05)


def _wf(name: str, **kw) -> WorkflowConfig:
    return WorkflowConfig(
        name=name,
        block=_quick,
        spending_limit={"cpu_hours": 1.0},
        resources={"cpus": 1},
        **kw,
    )


def _run(controller, workflows, **spec_kw):
    spec = CampaignSpec(
        name="finish",
        budget=CampaignBudget(
            capacity={"cpus": 8},
            max_concurrent_workflows=2,
            max_concurrency_per_workflow=2,
            spending=spec_kw.pop("spending", None) or {},
        ),
        controller=controller,
        workflows=workflows,
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
        idle_exit_s=1.0,
        **spec_kw,
    )
    return asyncio.run(asyncio.wait_for(CampaignManager().run(spec), timeout=60.0))


class RaisingOnComplete(CampaignController):
    def on_complete(self, result) -> None:
        super().on_complete(result)
        raise KeyError("bug in the controller's on_complete")


def test_raising_on_complete_still_triggers_dependencies(caplog) -> None:
    with caplog.at_level("INFO", logger="src.aucam.campaign"):
        outcome = _run(
            RaisingOnComplete(),
            [_wf("src"), _wf("tgt", launch_on_start=False)],
            dependencies=[WorkflowDependency(source="src", target="tgt")],
        )
    assert outcome.completed == {"src": 1, "tgt": 1}  # tgt ran after src
    assert "controller.on_complete raised (1 so far)" in caplog.text
    assert "hook_errors=2" in caplog.text  # once for src, once for tgt


class RaisingOutcomePolicy(FIFOSchedulingPolicy):
    def on_outcome(self, request, result) -> None:
        raise RuntimeError("bug in the scheduling policy")


class LaunchTwo(CampaignController):
    sent = False

    def decide(self, obs) -> PolicyResult:
        reqs = []
        if not self.sent:
            self.sent = True
            reqs = [LaunchRequest.make("a"), LaunchRequest.make("a")]
        return PolicyResult(launch_requests=reqs, terminate=self.completed.get("a", 0) >= 2)


def test_raising_policy_on_outcome_is_contained(caplog) -> None:
    ctl = LaunchTwo()
    with caplog.at_level("ERROR", logger="src.aucam.campaign"):
        outcome = _run(
            ctl,
            [_wf("a", launch_on_start=False)],
            scheduling_policy=RaisingOutcomePolicy(),
        )
    assert outcome.exit_reason == "controller_terminate"
    assert ctl.completed == {"a": 2}  # on_complete ran although on_outcome raised
    assert "policy.on_outcome raised" in caplog.text


def test_raising_on_completion_hook_is_contained() -> None:
    def hook(result) -> None:
        raise ValueError("bug in on_completion")

    outcome = _run(
        CampaignController(),
        [_wf("src", on_completion=hook), _wf("tgt", launch_on_start=False)],
        dependencies=[WorkflowDependency(source="src", target="tgt")],
    )
    assert outcome.completed == {"src": 1, "tgt": 1}


class SecondAfterFirst(CampaignController):
    """Launch "first"; once nothing runs, launch "second"."""

    def __init__(self) -> None:
        super().__init__()
        self.cycles = 0
        self.second_sent = False

    def decide(self, obs) -> PolicyResult:
        self.cycles += 1
        if self.cycles == 1:
            return PolicyResult(launch_requests=[LaunchRequest.make("first")])
        if not self.second_sent and self.cycles > 3 and not obs["running"]:
            self.second_sent = True
            return PolicyResult(launch_requests=[LaunchRequest.make("second")])
        return PolicyResult(terminate=self.completed.get("second", 0) >= 1)


def test_internal_error_before_charging_releases_the_hold(monkeypatch, caplog) -> None:
    # Campaign limit 1.5 cpu-hours; each run holds 1.0 while it runs.  If the
    # first run's hold stayed after an error, the second could never start.
    calls = {"n": 0}
    real = _CampaignInstance._compute_workflow_spent

    def failing_once(self, *args, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("bug while computing spending")
        return real(self, *args, **kw)

    monkeypatch.setattr(_CampaignInstance, "_compute_workflow_spent", failing_once)
    ctl = SecondAfterFirst()
    with caplog.at_level("INFO", logger="src.aucam.campaign"):
        outcome = _run(
            ctl,
            [_wf("first", launch_on_start=False), _wf("second", launch_on_start=False)],
            spending={"cpu_hours": 1.5},
        )
    assert outcome.exit_reason == "controller_terminate"
    assert ctl.completed.get("second") == 1  # launched: the hold was released
    assert outcome.spent["cpu_hours"] < 0.01  # charged resources x a short run
    assert "error while finishing" in caplog.text
    assert "finish_errors=1" in caplog.text


def test_internal_error_after_charging_still_triggers_dependencies(monkeypatch) -> None:
    def failing(self, *args, **kw):
        raise RuntimeError("bug while recording totals")

    monkeypatch.setattr(_CampaignInstance, "_record_type_totals", failing)
    outcome = _run(
        CampaignController(),
        [_wf("src"), _wf("tgt", launch_on_start=False)],
        dependencies=[WorkflowDependency(source="src", target="tgt", condition=lambda r: True)],
    )
    assert outcome.completed.get("tgt") == 1
