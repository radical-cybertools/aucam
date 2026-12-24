"""What a campaign's own summary says about misreporting workflows.

A batch job's user reads the summary, not the log — and under Dragon the log
may be swallowed altogether.  So three things a campaign used to keep to
itself are now in CampaignOutcome and the SUMMARY line:

  - report_issues: values AuCaM had to drop or replace, by workflow type and
    field, so a workflow that misreports is visible at all;
  - goals_without_data: a goal whose metric never got a usable number, with
    the workflow types that reported it and what they sent (the controller
    and the workflow disagreeing about a metric used to end as a campaign
    that quietly ran to its budget);
  - failure_examples: the first error per workflow type, since the traceback
    only ever reached the log.
"""

from __future__ import annotations

import asyncio
import logging
import numbers

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    CostCancelRule,
    Goal,
    PolicyResult,
    WorkflowConfig,
    WorkflowReporter,
)
from tests.engine import run_campaign


class UpTo(CampaignController):
    """Keeps launching "wf"; terminates after n finished runs."""

    def __init__(self, n: int, goals: list | None = None) -> None:
        super().__init__(launch=["wf"])
        self.n = n
        self.results: list = []
        self._my_goals = goals or []

    def goals(self) -> list:
        return self._my_goals

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)

    def decide(self, obs: dict) -> PolicyResult:
        res = super().decide(obs)
        res.terminate = len(self.results) >= self.n
        return res


def _spec(block, ctl) -> CampaignSpec:
    return CampaignSpec(
        name="summary",
        budget=CampaignBudget(
            capacity={"cpus": 64},
            max_concurrent_workflows=1,
            max_concurrency_per_workflow=1,
        ),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                name="wf",
                workflow=block,
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
            )
        ],
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
    )


def _run(spec):
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))


# ── report_issues ───────────────────────────────────────────────────────────


async def misreports(flow, reporter: WorkflowReporter) -> None:
    for _ in range(3):
        await reporter.emit(score=0.5, metrics={"cpu_hours": "n/a", "cpus_in_use": "two"})
        await asyncio.sleep(0.05)


def test_report_issues_name_the_workflow_type_and_fields():
    out = _run(_spec(misreports, UpTo(2)))
    assert "wf" in out.report_issues, out.report_issues
    fields = out.report_issues["wf"]
    assert fields.get("cpu_hours", 0) >= 1
    assert fields.get("cpus_in_use", 0) >= 1


async def reports_well(flow, reporter: WorkflowReporter) -> None:
    await reporter.emit(score=0.5, metrics={"cpu_hours": 0.001, "sim_score": 1.0})
    await asyncio.sleep(0.05)


def test_a_clean_campaign_reports_no_issues():
    out = _run(_spec(reports_well, UpTo(2)))
    assert out.report_issues == {}
    assert out.goals_without_data == {}
    assert out.failure_examples == {}


# ── goals_without_data ──────────────────────────────────────────────────────


async def text_score(flow, reporter: WorkflowReporter) -> None:
    # Neither clean_report nor anything else rejects this: a score may be a
    # dict for richer policies.  The goal simply never gets a number.
    await reporter.emit(score="high", metrics={"sim_score": "high"})
    await asyncio.sleep(0.05)


def _goal() -> Goal:
    return Goal(name="quality", metric="sim_score", threshold=0.9, direction="maximize")


def test_a_metric_reported_as_text_is_named_with_its_workflow(caplog):
    ctl = UpTo(6, goals=[_goal()])
    with caplog.at_level(logging.WARNING, logger="aucam"):
        out = _run(_spec(text_score, ctl))
    assert "sim_score" in out.goals_without_data
    why = out.goals_without_data["sim_score"]
    assert "wf" in why and "'high'" in why and "not a number" in why
    assert "this goal cannot be reached" in caplog.text


async def no_metric_at_all(flow, reporter: WorkflowReporter) -> None:
    await reporter.emit(score=1.0, metrics={"something_else": 1.0})
    await asyncio.sleep(0.05)


def test_a_metric_no_workflow_reports_is_named_as_missing():
    ctl = UpTo(6, goals=[_goal()])
    out = _run(_spec(no_metric_at_all, ctl))
    why = out.goals_without_data.get("sim_score", "")
    assert "no report" in why and "sim_score" in why


def test_nothing_is_said_before_enough_workflows_have_finished():
    # One completion is not evidence: with several types feeding a metric the
    # first to finish may not be the one that reports it.
    ctl = UpTo(1, goals=[_goal()])
    out = _run(_spec(text_score, ctl))
    assert out.goals_without_data == {}


def test_a_goal_that_does_get_data_is_not_listed():
    async def good(flow, reporter: WorkflowReporter) -> None:
        await reporter.emit(score=1.0, metrics={"sim_score": 1.0})
        await asyncio.sleep(0.05)

    ctl = UpTo(6, goals=[_goal()])
    out = _run(_spec(good, ctl))
    assert out.goals_without_data == {}


def _n_of(count: int, **kw) -> Goal:
    return Goal("n", metric="sim_score", threshold=0.9, direction="maximize", count=count, **kw)


def test_a_count_goal_without_data_is_listed_too(caplog):
    with caplog.at_level(logging.WARNING, logger="aucam"):
        out = _run(_spec(no_metric_at_all, UpTo(6, goals=[_n_of(2)])))
    assert "no report" in out.goals_without_data.get("sim_score", "")
    assert caplog.text.count("this goal cannot be reached") == 1  # not once per cycle


def test_a_count_goal_with_data_is_not_listed_while_unmet():
    # The metric arrives; too few workflows have met the threshold so far.
    out = _run(_spec(reports_well, UpTo(6, goals=[_n_of(50)])))
    assert out.goals_without_data == {}


def test_a_goal_after_an_unmet_one_is_listed():
    unmet = Goal("unmet", metric="something_else", threshold=99.0, direction="maximize")
    out = _run(_spec(no_metric_at_all, UpTo(6, goals=[unmet, _goal()])))
    assert set(out.goals_without_data) == {"sim_score"}


def test_a_goal_on_a_type_that_has_not_finished_yet_is_not_listed():
    # e.g. an analysis that starts after the simulations
    goals = [_n_of(2, workflows=("analysis",))]
    out = _run(_spec(no_metric_at_all, UpTo(6, goals=goals)))
    assert out.goals_without_data == {}


@numbers.Real.register
class Scalar:
    """Stands in for np.float32: a real number that is not a float."""

    def __init__(self, value: float) -> None:
        self.value = value

    def __float__(self) -> float:
        return self.value

    def __gt__(self, other) -> bool:
        return self.value > float(other)

    def __lt__(self, other) -> bool:
        return self.value < float(other)


class Observes(UpTo):
    """UpTo whose observe() returns `value` as sim_score."""

    def __init__(self, n: int, value, goal: Goal) -> None:
        super().__init__(n, goals=[goal])
        self.value = value

    def observe(self, *args, **kwargs) -> dict:
        obs = super().observe(*args, **kwargs)
        if self.value is not None:
            obs["sim_score"] = self.value
        return obs


def test_a_numpy_like_observation_meets_a_goal():
    out = _run(_spec(no_metric_at_all, Observes(6, Scalar(0.95), _goal())))
    assert out.exit_reason == "goals_satisfied"


def test_a_numpy_like_report_meets_a_goal():
    async def block(flow, reporter: WorkflowReporter) -> None:
        await reporter.emit(score=1.0, metrics={"sim_score": Scalar(0.95)})

    out = _run(_spec(block, UpTo(6, goals=[_goal()])))
    assert out.exit_reason == "goals_satisfied"


def test_cost_cancel_rule_sees_numpy_like_scores_improve():
    rule = CostCancelRule("wf", max_without_improvement={"gpu_hours": 1.0})
    for step in range(1, 5):
        assert rule.check("wf.1", Scalar(float(step)), {"gpu_hours": 1.0 * step}) is None


def test_text_from_observe_is_named_as_the_cause():
    out = _run(_spec(no_metric_at_all, Observes(6, "high", _goal())))
    assert out.goals_without_data["sim_score"] == "observe() returned 'high', which is not a number"


def test_an_observation_goal_without_the_key_says_so():
    goal = Goal("q", "sim_score", 0.9, "maximize", source="observation")
    out = _run(_spec(reports_well, Observes(6, None, goal)))
    assert out.goals_without_data["sim_score"] == "observe() returned no 'sim_score'"


# ── failure_examples ────────────────────────────────────────────────────────


async def broken(flow, reporter: WorkflowReporter) -> None:
    await asyncio.sleep(0.01)
    raise ModuleNotFoundError("No module named 'gemmi'")


def test_the_first_error_per_workflow_type_is_kept():
    out = _run(_spec(broken, UpTo(3)))
    assert out.failure_examples.get("wf") == "ModuleNotFoundError: No module named 'gemmi'"


def test_the_error_is_one_line_and_bounded():
    async def wordy(flow, reporter: WorkflowReporter) -> None:
        await asyncio.sleep(0.01)
        raise RuntimeError("x" * 500 + "\nsecond line")

    out = _run(_spec(wordy, UpTo(2)))
    text = out.failure_examples["wf"]
    assert len(text) <= 200
    assert "\n" not in text
