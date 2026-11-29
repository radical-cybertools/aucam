"""Malformed workflow reports must not end, stall or mis-charge a campaign (C2).

Reports come from workflow code or other programs (aucam-report), so any
field may have a wrong type.  AuCaM cleans each report where it reads it,
and a policy cycle that still fails is skipped, not fatal.
"""

from __future__ import annotations

import asyncio
import math
import time

import pytest

from src.aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
)
from src.aucam.campaign import _CampaignInstance, _reported_amount
from src.aucam.reporter import WorkflowReport, clean_report

# ── clean_report / from_dict ────────────────────────────────────────────────


def _report(**kw) -> WorkflowReport:
    return WorkflowReport(wf_id="w", score=1.0, **kw)


def test_good_report_is_unchanged() -> None:
    r = _report(metrics={"cpu_seconds": 3.0, "node_id": "cn1", "loss": [1, 2]}, iteration=2)
    before = (dict(r.metrics), r.emitted_at, r.iteration)
    assert clean_report(r) is r
    assert (r.metrics, r.emitted_at, r.iteration) == before


@pytest.mark.parametrize("metrics", ["n/a", 5, [1, 2], None])
def test_metrics_that_are_not_a_dict_become_empty(metrics) -> None:
    assert clean_report(_report(metrics=metrics)).metrics == {}


def test_known_numeric_metrics_are_numbers_or_dropped() -> None:
    r = clean_report(
        _report(
            metrics={
                "cpu_seconds": "n/a",
                "gpu_seconds": "12.5",
                "cpu_hours": float("nan"),
                "gpu_hours": True,
                "my_metric": "kept as is",
            }
        )
    )
    assert r.metrics == {"gpu_seconds": 12.5, "my_metric": "kept as is"}


def test_node_names_become_strings_or_are_dropped() -> None:
    assert clean_report(_report(metrics={"node_id": 42})).metrics == {"node_id": "42"}
    assert clean_report(_report(metrics={"node": {"x": 1}})).metrics == {}


@pytest.mark.parametrize("emitted_at", ["yesterday", None, float("inf"), [1]])
def test_bad_emitted_at_becomes_read_time(emitted_at) -> None:
    before = time.time()
    r = clean_report(_report(emitted_at=emitted_at))
    assert before <= r.emitted_at <= time.time()


@pytest.mark.parametrize(("value", "expected"), [("3", 3), (3.0, 3), ("x", 0), (2.5, 0), (True, 0)])
def test_iteration_is_an_integer(value, expected) -> None:
    assert clean_report(_report(iteration=value)).iteration == expected


@pytest.mark.parametrize(("value", "expected"), [(1, 1), ("2", 2), ("bad", None), (None, None)])
def test_returncode_is_an_integer_or_none(value, expected) -> None:
    assert clean_report(_report(returncode=value)).returncode == expected


def test_from_dict_ignores_unknown_keys_and_cleans(caplog) -> None:
    data = {
        "wf_id": "w2",
        "score": 0.5,
        "metrics": {"cpu_seconds": "oops"},
        "emitted_at": "now",
        "iteration": 1,
        "future_field": 7,
    }
    with caplog.at_level("WARNING", logger="src.aucam.reporter"):
        r = WorkflowReport.from_dict(data, "w2")
    assert (r.wf_id, r.score, r.metrics, r.iteration) == ("w2", 0.5, {}, 1)
    assert math.isfinite(r.emitted_at)
    assert "future_field" in caplog.text


def test_warnings_are_logged_once_per_workflow_and_field(caplog) -> None:
    with caplog.at_level("WARNING", logger="src.aucam.reporter"):
        for _ in range(5):
            clean_report(WorkflowReport(wf_id="once", score=None, metrics="bad"))
    assert caplog.text.count("once") == 1


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.5, 1.5),
        ("1.5", 1.5),
        (0, 0.0),
        ("1.5h", None),
        (-1.0, None),
        (float("nan"), None),
        (True, None),
        (None, None),
        ([1], None),
        (10**400, None),
    ],
)
def test_reported_amount(value, expected) -> None:
    assert _reported_amount(value) == expected


# ── in a campaign ───────────────────────────────────────────────────────────


class RunAll(CampaignController):
    """Launch each type once; stop when all have finished."""

    def __init__(self, types: list[str]) -> None:
        super().__init__()
        self._types = types
        self._sent = False
        self.results: list = []

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)

    def decide(self, obs) -> PolicyResult:
        reqs = []
        if not self._sent:
            self._sent = True
            reqs = [LaunchRequest.make(t) for t in self._types]
        return PolicyResult(launch_requests=reqs, terminate=len(self.results) >= len(self._types))


def _spec(blocks: dict, budget_kw: dict | None = None) -> tuple[CampaignSpec, RunAll]:
    ctl = RunAll(list(blocks))
    spec = CampaignSpec(
        name="reports",
        budget=CampaignBudget(
            capacity={"cpus": 8},
            max_concurrent_workflows=4,
            max_concurrency_per_workflow=4,
            **(budget_kw or {}),
        ),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                name=name,
                block=fn,
                launch_on_start=False,
                spending_limit={"cpu_hours": 1.0},
                resources={"cpus": 1},
            )
            for name, fn in blocks.items()
        ],
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )
    return spec, ctl


async def _good(reporter) -> None:
    await reporter.emit(score=1.0)
    await asyncio.sleep(0.5)


async def _bad_live(reporter) -> None:
    # Live reports AuCaM reads every policy cycle.
    await reporter.emit(score=1.0, metrics={"cpu_seconds": "n/a", "node_id": 42})
    await asyncio.sleep(0.3)
    await reporter.emit(score=2.0, metrics="not a dict", iteration="x")
    await asyncio.sleep(0.3)


async def _bad_final(reporter) -> None:
    # Final report: read when the workflow is charged.
    await reporter.emit(score=3.0, metrics={"cpu_hours": "1.5h"})


def test_malformed_reports_do_not_end_the_campaign() -> None:
    spec, ctl = _spec({"good": _good, "bad_live": _bad_live, "bad_final": _bad_final})
    outcome = asyncio.run(asyncio.wait_for(CampaignManager().run(spec), timeout=60.0))
    assert outcome.exit_reason == "controller_terminate"
    assert outcome.completed == {"good": 1, "bad_live": 1, "bad_final": 1}
    assert {r.workflow_type: r.final_score for r in ctl.results} == {
        "good": 1.0,
        "bad_live": 2.0,
        "bad_final": 3.0,
    }


def test_unparsable_reported_spending_releases_the_hold() -> None:
    # The run's limit is held while it runs; a bad final cpu_hours must not
    # keep it held (it is charged resources x run time instead).
    spec, _ = _spec({"bad_final": _bad_final}, {"spending": {"cpu_hours": 10.0}})
    outcome = asyncio.run(asyncio.wait_for(CampaignManager().run(spec), timeout=60.0))
    assert outcome.completed == {"bad_final": 1}
    assert 0 < outcome.spent["cpu_hours"] < 0.01  # ~1 CPU x a fraction of a second


def test_a_failing_policy_cycle_is_skipped(monkeypatch, caplog) -> None:
    calls = {"n": 0}
    real = _CampaignInstance._collect_telemetry

    def flaky(self):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("boom in the policy cycle")
        return real(self)

    monkeypatch.setattr(_CampaignInstance, "_collect_telemetry", flaky)
    spec, _ = _spec({"good": _good})
    with caplog.at_level("ERROR", logger="src.aucam.campaign"):
        outcome = asyncio.run(asyncio.wait_for(CampaignManager().run(spec), timeout=60.0))
    assert outcome.completed == {"good": 1}
    assert "policy cycle failed (2 so far)" in caplog.text
