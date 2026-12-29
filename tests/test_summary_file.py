"""The end-of-campaign summary, written to a file.

A log line can be lost -- under Dragon a workflow that reconfigures root
logging takes AuCaM's own records with it -- so the same facts go to
`CampaignSpec.summary_path`, and `format_campaign_summary` is public so a
campaign can print the block or add sections of its own.
"""

from __future__ import annotations

import asyncio

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignDecision,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    format_campaign_summary,
)
from aucam.types import CampaignOutcome
from tests.engine import run_campaign


def _outcome(**kw) -> CampaignOutcome:
    base = dict(
        campaign_name="c",
        completed={"sim": 2},
        cancelled={"sim": 1},
        failed={},
        elapsed_s=12.5,
        goal_reached=True,
        exit_reason="goals_satisfied",
        spent={"cpu_hours": 1.5},
    )
    base.update(kw)
    return CampaignOutcome(**base)


def test_the_summary_says_how_the_campaign_ended() -> None:
    text = format_campaign_summary(_outcome())
    assert "CAMPAIGN SUMMARY  c" in text
    assert "exit             : goals_satisfied" in text
    assert "goal reached     : True" in text
    assert "elapsed          : 12.5s" in text
    assert "workflows run    : 3" in text
    assert "completed      : 2" in text
    assert "cancelled      : 1  (cancel rate 33%)" in text
    assert "cpu_hours           : 1.500000" in text
    assert text.endswith("\n")


def test_it_carries_the_problems_a_log_would_have_held() -> None:
    text = format_campaign_summary(
        _outcome(
            failure_examples={"sim": "exited 1: out of memory"},
            goals_without_data={"score": "no workflow reported it"},
            report_issues={"sim": {"cpu_hours": 3}},
        )
    )
    assert "exited 1: out of memory" in text
    assert "no workflow reported it" in text
    assert "cpu_hours x3" in text


def test_it_names_the_types_that_did_not_run() -> None:
    text = format_campaign_summary(
        _outcome(
            quarantined={"sim": "2 runs failed without producing anything"},
            quarantine_dropped=5,
            stranded={"analysis": "every source of this type is set aside: ['sim']"},
        )
    )
    assert "sim                 : 2 runs failed without producing anything" in text
    assert "requests dropped    : 5" in text
    assert "analysis            : every source of this type is set aside" in text
    assert "set aside" not in format_campaign_summary(_outcome())


def test_it_says_why_the_controller_stopped_workflows() -> None:
    many = {f"score {i}": 1 for i in range(9)}
    text = format_campaign_summary(_outcome(stop_reasons={"sim": {**many, "two\nlines": 3}}))
    assert "sim                 : two lines  (x3)" in text
    assert text.count("sim                 : score") == 4
    assert "sim                 : 5 more, for other reasons" in text


class StopsBoth(CampaignController):
    """Stops one run for good and finishes the other, and says why."""

    def decide(self, obs: dict) -> PolicyResult:
        res = PolicyResult()
        for wf_id, wf_type in obs["wf_types"].items():
            if wf_id in obs["live_reports"]:
                bad = wf_type == "bad"
                res.decisions[wf_id] = CampaignDecision.CANCEL if bad else CampaignDecision.FINISH
                res.reasons[wf_id] = "diverged" if bad else "converged"
        return res


def test_the_outcome_keeps_the_controllers_reasons(tmp_path) -> None:
    async def work(flow, reporter) -> None:
        await reporter.emit(score=1.0, metrics={})
        await asyncio.sleep(30)

    async def quick(flow) -> None:
        pass

    def wf(name, fn):
        return WorkflowConfig(
            name=name, workflow=fn, resources={"cpus": 1}, spending_limit={"cpu_hours": 1.0}
        )

    spec = CampaignSpec(
        name="why",
        budget=CampaignBudget(max_concurrent_workflows=3, max_concurrency_per_workflow=1),
        controller=StopsBoth(),
        workflows=[wf("bad", work), wf("good", work), wf("quick", quick)],
        policy_interval_s=0.02,
        idle_exit_s=0.2,
        shutdown_timeout_s=5.0,
        summary_path=str(tmp_path / "s.txt"),
    )
    out = asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))
    assert out.stop_reasons == {"bad": {"diverged": 1}, "good": {"converged": 1}}
    assert "bad                 : diverged" in (tmp_path / "s.txt").read_text()


def test_a_single_workflow_type_gets_no_by_type_table() -> None:
    assert "by workflow type" not in format_campaign_summary(_outcome())
    many = format_campaign_summary(_outcome(completed={"sim": 1, "analysis": 1}))
    assert "by workflow type" in many and "analysis" in many


async def _work(flow) -> None:
    await asyncio.sleep(0.01)


class One(CampaignController):
    def __init__(self) -> None:
        super().__init__()
        self.sent, self.done = False, []

    def observe(self, queue_snapshot, budget, running=None, **kwargs):
        return {}

    def decide(self, obs: dict) -> PolicyResult:
        res = PolicyResult()
        if not self.sent:
            self.sent = True
            res.launch_requests = [LaunchRequest.make("sim")]
        res.terminate = bool(self.done)
        return res

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.done.append(result)

    def is_goal_reached(self) -> bool:
        return bool(self.done)


def _run(summary_path) -> CampaignOutcome:
    spec = CampaignSpec(
        name="written",
        budget=CampaignBudget(max_concurrent_workflows=1, max_concurrency_per_workflow=1),
        controller=One(),
        workflows=[
            WorkflowConfig(
                name="sim", workflow=_work, resources={"cpus": 1}, spending_limit={"cpu_hours": 1.0}
            )
        ],
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
        summary_path=None if summary_path is None else str(summary_path),
    )
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60.0))


def test_a_campaign_writes_its_summary_where_it_was_told(tmp_path) -> None:
    path = tmp_path / "deep" / "run.txt"  # its directory does not exist yet
    outcome = _run(path)
    assert path.read_text() == format_campaign_summary(outcome)
    assert "written" in path.read_text()


def test_a_directory_gets_the_campaign_s_own_file(tmp_path) -> None:
    _run(tmp_path)
    assert (tmp_path / "written_summary.txt").is_file()


def test_without_a_path_nothing_is_written(tmp_path) -> None:
    before = set(tmp_path.iterdir())
    _run(None)
    assert set(tmp_path.iterdir()) == before


def test_a_path_that_cannot_be_written_does_not_fail_the_campaign(tmp_path, caplog) -> None:
    blocked = tmp_path / "a-file"
    blocked.write_text("not a directory")
    with caplog.at_level("WARNING", logger="aucam.manager"):
        outcome = _run(blocked / "inside" / "run.txt")
    assert outcome.exit_reason  # the campaign still finished and reported
    assert any("could not write the summary" in m for m in caplog.messages), caplog.messages


def test_an_empty_path_is_rejected_when_the_spec_is_built() -> None:
    with pytest.raises(ValueError, match="summary_path"):
        CampaignSpec(
            name="c",
            budget=CampaignBudget(max_concurrent_workflows=1, max_concurrency_per_workflow=1),
            controller=One(),
            workflows=[
                WorkflowConfig(
                    name="sim",
                    workflow=_work,
                    resources={"cpus": 1},
                    spending_limit={"cpu_hours": 1.0},
                )
            ],
            summary_path="  ",
        )


def test_a_grouped_controller_summary_is_unfolded() -> None:
    """A controller that groups its numbers must not land as a dict's repr."""
    text = format_campaign_summary(
        _outcome(summary={"impress": {"n": 3, "best_progress": 1.0}, "note": "flat"})
    )
    assert "    impress:" in text
    assert "      n                   : 3" in text
    assert "    note                : flat" in text
    assert "{" not in text  # no repr of a dict anywhere in the block
