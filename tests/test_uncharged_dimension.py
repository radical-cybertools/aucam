"""A dimension the campaign limits is never left uncharged in silence.

A few CPU-seconds from ``resources`` used to be enough for AuCaM to consider a
workflow charged, though the campaign limited llm_tokens and nobody reported any.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    PolicyResult,
    WorkflowConfig,
    format_campaign_summary,
)

from .engine import run_campaign


def _reports(**metrics):
    async def work(flow, reporter) -> None:
        await reporter.emit(score=1.0, metrics=metrics)

    return work


def _type(name: str, workflow, limit=None, **kw) -> WorkflowConfig:
    kw.setdefault("resources", {"cpus": 1})
    return WorkflowConfig(
        name=name,
        workflow=workflow,
        spending_limit=limit or {"llm_tokens": 20.0},
        launch_on_start=False,
        **kw,
    )


def _spec(workflows, controller, spending=None) -> CampaignSpec:
    return CampaignSpec(
        name="units",
        budget=CampaignBudget(1, 1, spending=spending or {"llm_tokens": 1000.0}),
        controller=controller,
        workflows=workflows,
        policy_interval_s=0.02,
        idle_exit_s=0.3,
        shutdown_timeout_s=5.0,
    )


def _run(spec):
    return asyncio.run(asyncio.wait_for(run_campaign(spec), 60))


SIM = _type("sim", _reports(cpu_hours=0.01), {"cpu_hours": 1.0})


@pytest.mark.parametrize(
    "metrics", [{}, {"cpu_hours": 0.01}, {"tokens": 15.0}], ids=["none", "cpu only", "wrong name"]
)
def test_a_type_that_does_not_report_a_limited_dimension_is_set_aside(metrics) -> None:
    ctl = CampaignController(launch=["agent", "sim"], goal_type="sim", goal_n=5)
    out = _run(
        _spec([_type("agent", _reports(**metrics)), SIM], ctl, {"llm_tokens": 1e3, "cpu_hours": 9})
    )
    assert out.completed == {"agent": 1, "sim": 5}
    assert out.uncharged == {"agent": ["llm_tokens"]}
    assert "without reporting llm_tokens" in out.quarantined["agent"]
    assert "not charged" in format_campaign_summary(out)
    for name in metrics:
        assert name in out.quarantined["agent"]  # a misspelled name is there to see


def test_the_campaign_ends_if_its_goal_needs_that_type() -> None:
    ctl = CampaignController(launch=["agent"], goal_type="agent", goal_n=5)
    out = _run(_spec([_type("agent", _reports()), SIM], ctl))
    assert out.exit_reason == "goal_type_quarantined"
    assert out.completed == {"agent": 1}


def test_the_only_type_goes_on_and_the_outcome_says_so(caplog) -> None:
    ctl = CampaignController(launch=["agent"], goal_type="agent", goal_n=4)
    with caplog.at_level(logging.ERROR):
        out = _run(_spec([_type("agent", _reports())], ctl))
    assert out.completed == {"agent": 4} and out.quarantined == {}
    assert out.uncharged == {"agent": ["llm_tokens"]}
    assert caplog.text.count("only workflow type left") == 1  # not once per run


@pytest.mark.parametrize("tokens", [0, 15.0])
def test_a_type_that_reports_it_is_charged(tokens) -> None:
    ctl = CampaignController(launch=["agent"], goal_type="agent", goal_n=4)
    out = _run(_spec([_type("agent", _reports(llm_tokens=tokens)), SIM], ctl))
    assert out.exit_reason == "goals_satisfied"
    assert out.uncharged == {} and out.quarantined == {}
    assert out.spent["llm_tokens"] == 4 * tokens


def test_a_type_whose_limit_does_not_name_it_is_not_expected_to_report_it() -> None:
    ctl = CampaignController(launch=["sim"], goal_type="sim", goal_n=4)
    agent = _type("agent", _reports(llm_tokens=1.0))
    out = _run(_spec([SIM, agent], ctl, {"cpu_hours": 9.0, "llm_tokens": 1e3}))
    assert out.exit_reason == "goals_satisfied" and out.uncharged == {}


def test_a_cost_rate_for_one_dimension_does_not_hide_another() -> None:
    ctl = CampaignController(launch=["agent"], goal_type="agent", goal_n=4)
    both = {"cpu_hours": 9.0, "llm_tokens": 1e3}
    agent = _type(
        "agent",
        _reports(),
        {"cpu_hours": 1.0, "llm_tokens": 20.0},
        cost_rate={"llm_tokens": 3600.0},
    )
    out = _run(_spec([agent, SIM], ctl, both))
    assert out.uncharged == {"agent": ["cpu_hours"]}


@pytest.mark.parametrize(
    ("limit", "kw", "says"),
    [
        ({"llm_tokens": 20.0}, {}, ["llm_tokens", "exactly that name"]),
        (
            {"llm_tokens": 20.0, "cpu_hours": 1.0},
            {"cost_rate": {"llm_tokens": 5.0}},
            ["cpu_hours", "cost_rate replaces"],
        ),
        ({"llm_tokens": 20.0}, {"cost_rate": {"llm_tokens": 5.0}}, []),
        ({"cpu_hours": 1.0}, {}, []),
    ],
)
def test_the_spec_warns_before_the_campaign_starts(caplog, limit, kw, says) -> None:
    with caplog.at_level(logging.WARNING):
        _spec(
            [_type("agent", _reports(), limit, **kw)],
            CampaignController(),
            {"cpu_hours": 9.0, "llm_tokens": 1e3},
        )
    assert bool(caplog.text) == bool(says)
    for text in says:
        assert text in caplog.text


def test_a_type_added_while_the_campaign_runs_is_warned_about(caplog) -> None:
    class Adds(CampaignController):
        def decide(self, obs: dict) -> PolicyResult:
            return PolicyResult(add_workflows=[late])

    late = _type("late", _reports(llm_tokens=1.0))
    with caplog.at_level(logging.WARNING):
        _run(_spec([SIM], Adds()))
    assert caplog.text.count("workflow type 'late' has a spending_limit") == 1
