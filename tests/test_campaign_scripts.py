"""The campaigns' own code: what they save, how they go on, and how they end."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from aucam import CampaignOutcome, SchedulingContext, WorkflowResult
from aucam.queue import QueueSnapshot
from aucam.types import LaunchRequest

from .test_demo_and_ddsim_cpus import _load

# ── The exit code of run_campaign.py ──────────────────────────────────────────


def _outcome(reason: str, completed: int = 0, failed: int = 0) -> CampaignOutcome:
    return CampaignOutcome(
        campaign_name="c",
        completed={"sim": completed} if completed else {},
        cancelled={},
        failed={"sim": failed} if failed else {},
        elapsed_s=1.0,
        goal_reached=reason == "goals_satisfied",
        exit_reason=reason,
    )


@pytest.mark.parametrize("campaign", ["ddsim_aucam", "hpc_campaign", "impress_campaign"])
def test_exit_code(campaign) -> None:
    exit_code = _load(campaign, "run_campaign")._exit_code
    assert exit_code(_outcome("goals_satisfied", 3)) == 0
    assert exit_code(_outcome("spending_limit", 3, 1)) == 0
    assert exit_code(_outcome("campaign_idle", 3)) == 0
    assert exit_code(_outcome("spending_limit")) == 1  # nothing fitted the budget
    assert exit_code(_outcome("campaign_idle", 0, 72)) == 1
    assert exit_code(_outcome("consecutive_failures", 3, 3)) == 1
    assert exit_code(_outcome("signal", 3)) == 1


# ── impress: the policy's state ───────────────────────────────────────────────


def _result(wf_type: str, rc: int = 0) -> WorkflowResult:
    return WorkflowResult(f"c.{wf_type}.1", wf_type, rc, 1.0)


@pytest.mark.parametrize("name", ["bandit", "throughput", "even"])
def test_impress_saves_what_its_policy_learned(name) -> None:
    mod = _load("impress_campaign", "scheduler")

    def make():
        inner = mod.make_policy(name, reward_fn=lambda r: 1.0)
        return mod.RecordingPolicy(inner, lambda event: None)

    policy, request = make(), LaunchRequest.make("high")
    ctx = SchedulingContext({}, 2, 2, None, [], 0, "c")
    assert policy.select([request], ctx) == [request]
    policy.on_outcome(request, _result("high"))
    state = policy.state()
    assert state
    again = make()
    again.restore(state)
    assert again.state() == state


def test_the_even_split_counts_launches_not_selections() -> None:
    """A request that has to wait for budget is selected again on every try."""
    policy = _load("impress_campaign", "scheduler").make_policy("even", reward_fn=None)
    types = ["high", "marginal", "dead"]
    queue = [LaunchRequest.make(t) for t in types]

    def first(running: dict[str, int]) -> str:
        ctx = SchedulingContext(running, 1, 1, None, [], 0, "c")
        return policy.select(queue, ctx)[0].workflow_type

    for _ in range(10):  # selected ten times, never launched
        assert first({}) == "high"
    launched = []
    for _ in range(6):
        launched.append(first({}))
        policy.on_outcome(LaunchRequest.make(launched[-1]), _result(launched[-1]))
    assert launched == types * 2


# ── impress: what the YAML sets for --spec ────────────────────────────────────


def test_impress_settings_replace_the_offer_only_if_given(tmp_path) -> None:
    config = _load("impress_campaign", "config")
    path = tmp_path / "c.yaml"
    path.write_text("workflows:\n  impress:\n    score_floor: 0.2\n")
    impress = config.load_campaign(path).workflows.impress
    assert impress.overrides() == {} and impress.score_floor == 0.2
    path.write_text("workflows:\n  impress:\n    spending_limit: {gpu_hours: 0.5}\n")
    impress = config.load_campaign(path).workflows.impress
    assert impress.overrides() == {"spending_limit": {"gpu_hours": 0.5}}


# ── rose: a validation without a verdict ──────────────────────────────────────


@pytest.fixture
def rose(monkeypatch):
    """The controller, with stand-ins for what needs the ROSE package."""
    workflows = ModuleType("workflows")
    workflows.labelled = lambda path: 10
    workflows.projected_floor = lambda history: None
    monkeypatch.setitem(sys.modules, "workflows", workflows)
    mod = _load("rose_campaign", "controller")
    cfg = SimpleNamespace(
        targets=[SimpleNamespace(name="t", mse_threshold=1e-3)],
        rose=SimpleNamespace(strategies=["a", "b"], workdir=lambda *parts: "/".join(parts)),
        budget=SimpleNamespace(capacity={"cpus": 4}),
        controller=SimpleNamespace(
            policy="controller",
            slice_iterations=[2],
            seconds_per_iteration=30,
            kill_after=6,
            kill_span=3.0,
            kill_margin=1.1,
            stricter_after_failed_validation=0.8,
        ),
    )
    return mod.SliceController(cfg)


def _obs(running: dict[str, str] | None = None, queued: dict[str, int] | None = None) -> dict:
    queued = queued or {}
    return {
        "wf_types": running or {},
        "live_reports": {},
        "queue_snapshot": QueueSnapshot(sum(queued.values()), {}, queued, 0.0),
    }


def _slice_done(controller, strategy: str, met: bool) -> None:
    metrics = {"criterion_met": met, "best_mse": 5e-4, "iteration": 2}
    wf_type = f"learn_t_{strategy}"
    controller.on_complete(WorkflowResult(f"c.{wf_type}.1", wf_type, 0, 1.0, final_metrics=metrics))


def test_rose_waits_for_a_validation_and_goes_on_without_one(rose) -> None:
    assert len(rose.decide(_obs()).launch_requests) == 2
    _slice_done(rose, "a", met=True)
    _slice_done(rose, "b", met=False)
    # The verdict is still to come, queued or running.
    assert not rose.decide(_obs(queued={"validate_t": 1})).launch_requests
    assert not rose.decide(_obs(running={"c.v.1": "validate_t"})).launch_requests
    # It crashed: no metrics, so nothing says whose validation it was.
    rose.on_complete(WorkflowResult("c.v.1", "validate_t", 1, 1.0))
    requests = rose.decide(_obs()).launch_requests
    assert sorted(r.workflow_type for r in requests) == ["learn_t_a", "learn_t_b"]
    assert requests[0].context["criterion"] is None  # not a failed validation: no stricter bar
