"""C1 — controller fallback: a decide() that raises or is too slow does not end
the campaign; AuCaM uses the built-in rules for that cycle and logs which
decide made each cycle's decisions."""

from __future__ import annotations

import asyncio
import logging
import time

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    PolicyResult,
    WorkflowConfig,
    WorkflowReporter,
)

CAPACITY = {"cpus": 1024, "gpus": 64}  # the allocation tests run on


async def quick(reporter: WorkflowReporter) -> None:
    await asyncio.sleep(0.05)
    await reporter.emit(score=1.0)


class Faulty(CampaignController):
    """Rules: keep launching 'quick'; goal: goal_n completions.  decide() misbehaves
    in the given cycles ('raise', 'slow' or 'wrong'), otherwise uses the rules."""

    def __init__(self, faults: dict[int, str], slow_s: float = 1.0, goal_n: int = 3) -> None:
        super().__init__(launch=["quick"], goal_type="quick", goal_n=goal_n)
        self._faults = faults
        self._slow_s = slow_s
        self.calls = 0

    def decide(self, obs: dict) -> PolicyResult:
        self.calls += 1
        fault = self._faults.get(self.calls)
        if fault == "raise":
            raise RuntimeError("controller bug")
        if fault == "slow":
            time.sleep(self._slow_s)
        if fault == "wrong":
            return None  # type: ignore[return-value]
        return super().decide(obs)


def _run(ctl, decide_timeout_s=None):
    spec = CampaignSpec(
        name="fallback",
        budget=CampaignBudget(
            capacity=CAPACITY, max_concurrent_workflows=1, max_concurrency_per_workflow=1
        ),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="quick",
                block=quick,
            )
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
        decide_timeout_s=decide_timeout_s,
    )
    return asyncio.run(asyncio.wait_for(CampaignManager().run(spec), timeout=30.0))


def test_decide_raising_uses_fallback_and_campaign_reaches_goal(caplog):
    ctl = Faulty({1: "raise", 2: "raise", 3: "wrong"}, goal_n=8)
    with caplog.at_level(logging.INFO, logger="aucam"):
        out = _run(ctl)
    assert out.goal_reached
    assert out.controller_errors == 3
    text = caplog.text
    assert "decide() raised RuntimeError: controller bug" in text
    assert "decide=fallback(error)" in text
    assert "decide=controller" in text
    assert "controller_errors=3" in text  # SUMMARY line


def test_slow_decide_times_out_and_later_cycles_fall_back_until_it_returns(caplog):
    ctl = Faulty({1: "slow"}, slow_s=0.3, goal_n=12)
    t0 = time.monotonic()
    with caplog.at_level(logging.INFO, logger="aucam"):
        out = _run(ctl, decide_timeout_s=0.1)
    assert out.goal_reached
    assert out.controller_errors == 1  # the timeout; "busy" cycles are not errors
    text = caplog.text
    assert "decide() took longer than 0.1 s" in text
    assert "decide=fallback(timeout)" in text
    assert "decide=fallback(busy)" in text
    assert "decide=controller" in text
    assert time.monotonic() - t0 < 20


def test_stuck_decide_does_not_block_campaign_end():
    ctl = Faulty({n: "slow" for n in range(1, 100)}, slow_s=60.0)
    t0 = time.monotonic()
    out = _run(ctl, decide_timeout_s=0.1)
    assert out.goal_reached  # the built-in rules carried the campaign
    assert time.monotonic() - t0 < 20


def test_no_errors_when_decide_behaves():
    out = _run(Faulty({}))
    assert out.goal_reached and out.controller_errors == 0


class BadObserve(Faulty):
    """observe() raises in its first two cycles."""

    def __init__(self) -> None:
        super().__init__({}, goal_n=3)
        self.observed = 0

    def observe(self, **kw):
        self.observed += 1
        if self.observed <= 2:
            raise ValueError("observe bug")
        return super().observe(**kw)


def test_observe_raising_uses_base_observe(caplog):
    ctl = BadObserve()
    with caplog.at_level(logging.INFO, logger="aucam"):
        out = _run(ctl)
    assert out.goal_reached
    assert out.controller_errors == 2
    assert "observe() raised ValueError: observe bug" in caplog.text


# ── Failed policy cycles: guarded, and a run of them ends the campaign ────────


class AlwaysRaises(CampaignController):
    def __init__(self, goal_n: int = 1000) -> None:
        super().__init__(launch=["quick"], goal_type="quick", goal_n=goal_n)

    def decide(self, obs: dict) -> PolicyResult:
        raise RuntimeError("controller bug")


def _spec_with(ctl, **kw):
    return CampaignSpec(
        name="fallback",
        budget=CampaignBudget(
            capacity=CAPACITY, max_concurrent_workflows=1, max_concurrency_per_workflow=1
        ),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                name="quick", block=quick, spending_limit={"cpu_hours": 1.0}, resources={"cpus": 1}
            )
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
        **kw,
    )


def _go(spec):
    return asyncio.run(asyncio.wait_for(CampaignManager().run(spec), timeout=30.0))


def test_a_cycle_that_raises_is_skipped_and_the_campaign_goes_on(monkeypatch, caplog):
    from aucam import campaign as campaign_mod

    orig = campaign_mod._CampaignInstance._collect_telemetry
    calls = {"n": 0}

    def flaky(self):
        calls["n"] += 1
        if calls["n"] in (2, 3):
            raise ConnectionError("backend hiccup")
        return orig(self)

    monkeypatch.setattr(campaign_mod._CampaignInstance, "_collect_telemetry", flaky)
    with caplog.at_level(logging.INFO, logger="aucam"):
        out = _go(_spec_with(CampaignController(launch=["quick"], goal_type="quick", goal_n=5)))
    assert out.goal_reached
    assert out.cycle_errors == 2
    # The message carries upstream's "policy cycle failed (N so far)" phrasing as
    # well as ours since the 2026-12-09 merge, so that
    # tests/test_report_validation.py (upstream's) needs no fork-local edit. The
    # exception's type and message are the half this test cares about.
    assert "policy cycle failed (1 so far): ConnectionError: backend hiccup" in caplog.text
    assert "cycle_errors=2" in caplog.text  # SUMMARY line


def test_consecutive_failures_end_the_campaign(caplog):
    with caplog.at_level(logging.INFO, logger="aucam"):
        out = _go(_spec_with(AlwaysRaises(), max_consecutive_errors=3))
    assert out.exit_reason == "controller_failed"
    assert out.controller_errors == 3 and not out.goal_reached
    assert "3 policy cycles in a row failed" in caplog.text


def test_a_good_cycle_resets_the_count():
    class Alternating(CampaignController):
        def __init__(self) -> None:
            super().__init__(launch=["quick"], goal_type="quick", goal_n=6)
            self.calls = 0

        def decide(self, obs: dict) -> PolicyResult:
            self.calls += 1
            if self.calls % 2:
                raise RuntimeError("every other cycle")
            return super().decide(obs)

    out = _go(_spec_with(Alternating(), max_consecutive_errors=2))
    assert out.goal_reached and out.exit_reason == "goals_satisfied"
    assert out.controller_errors >= 2


def test_timeouts_do_not_count_toward_the_limit():
    ctl = Faulty({i: "slow" for i in range(1, 30)}, slow_s=0.15, goal_n=4)
    out = _go(_spec_with(ctl, decide_timeout_s=0.05, max_consecutive_errors=2))
    assert out.exit_reason != "controller_failed"
    assert out.goal_reached


def test_max_consecutive_errors_none_never_ends_the_campaign():
    ctl = AlwaysRaises(goal_n=5)
    out = _go(_spec_with(ctl, max_consecutive_errors=None))
    assert out.goal_reached  # the built-in rules did the work
    assert out.controller_errors >= 5


def test_max_consecutive_errors_is_checked():
    import pytest

    with pytest.raises(ValueError):
        _spec_with(CampaignController(), max_consecutive_errors=0)
