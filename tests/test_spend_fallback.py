"""A broken value in a report must not silently stop a dimension being charged.

clean_report() (C2) drops a reported value that is not a number, which left
two gaps in accounting:

  - cpu_hours / gpu_hours fell back to resources x run time with nothing in
    the log, so a dimension could lose its reported source unnoticed;
  - a dimension with no charge rate (llm_tokens and other reported-only ones)
    has nothing to fall back to, so it was charged *zero* — a workflow that
    had reported 900 tokens was charged none of them, for good.

Now: the fallback warns, and a dimension that cannot be estimated holds the
last amount the workflow reported.  A workflow whose reports are fine, and one
that never reported a usable amount, are both unaffected.
"""

from __future__ import annotations

import asyncio
import time

from aucam import LaunchRequest
from aucam.campaign import _CampaignInstance, _WorkflowInstance
from aucam.reporter import WorkflowReport, clean_report


def _inst(**kwargs) -> _WorkflowInstance:
    loop = asyncio.new_event_loop()
    try:
        fut = loop.create_future()
    finally:
        loop.close()
    inst = _WorkflowInstance(
        wf_id=f"w{time.monotonic_ns()}",  # a fresh id: _warn_once is once per id
        workflow_type="t",
        future=fut,
        started_at=time.time(),
        request=LaunchRequest.make("t"),
        resources={"cpus": 1},
        **kwargs,
    )
    inst.mark_running()
    return inst


def _cm() -> _CampaignInstance:
    cm = _CampaignInstance.__new__(_CampaignInstance)
    cm._flow = None
    cm._task_level = set()
    cm._task_usage = {}
    cm._active_tasks = {}
    return cm


def _report(**metrics) -> WorkflowReport:
    return clean_report(WorkflowReport(wf_id="w", score=1.0, metrics=dict(metrics)))


def _spend(reported_spend=None, wall_s=36.0, final_metrics=None, extra_keys=()):
    """_compute_workflow_spent() for 1 cpu over wall_s seconds."""
    spending, _profile = _CampaignInstance._compute_workflow_spent(
        _cm(),
        "w",
        {"cpu_hours": 1.0},
        wall_s,
        final_metrics or {},
        extra_keys,
        reported_spend,
    )
    return spending


# ── the final charge ────────────────────────────────────────────────────────


def test_a_usable_final_report_is_charged_as_reported() -> None:
    assert _spend(final_metrics={"cpu_hours": 0.12})["cpu_hours"] == 0.12


def test_no_report_ever_is_charged_resources_x_time() -> None:
    # 1 cpu for 36 s = 0.01 cpu_hours.
    assert _spend()["cpu_hours"] == 0.01


def test_a_broken_final_cpu_hours_is_estimated_from_the_resources() -> None:
    # The agreed rule: a dimension that can be estimated is estimated, even
    # though the workflow had reported 0.12 earlier.
    assert _spend(reported_spend={"cpu_hours": 0.12})["cpu_hours"] == 0.01


def test_a_dimension_with_no_charge_rate_holds_what_was_reported() -> None:
    # llm_tokens cannot be estimated; without this it would be charged nothing.
    spending = _spend(reported_spend={"llm_tokens": 900.0}, extra_keys=("llm_tokens",))
    assert spending["llm_tokens"] == 900.0
    assert spending["cpu_hours"] == 0.01  # unaffected


def test_a_usable_final_value_beats_the_last_reported_one() -> None:
    spending = _spend(
        reported_spend={"llm_tokens": 900.0},
        final_metrics={"llm_tokens": 1200},
        extra_keys=("llm_tokens",),
    )
    assert spending["llm_tokens"] == 1200.0


# ── the mid-run view ────────────────────────────────────────────────────────


def test_a_usable_amount_is_remembered() -> None:
    inst = _inst(spending_limit={"cpu_hours": 1.0})
    inst.last_report = _report(cpu_hours=0.08)
    out = _CampaignInstance._spent_so_far(_cm(), inst, time.time())
    assert out["cpu_hours"] == 0.08
    assert inst.reported_spend["cpu_hours"] == 0.08


def test_cpu_hours_falls_back_to_the_estimate_with_a_warning(caplog) -> None:
    inst = _inst(spending_limit={"cpu_hours": 1.0})
    cm = _cm()
    inst.last_report = _report(cpu_hours=0.08)
    _CampaignInstance._spent_so_far(cm, inst, time.time())

    inst.last_report = _report(cpu_hours="n/a")  # clean_report dropped it
    with caplog.at_level("WARNING"):
        out = _CampaignInstance._spent_so_far(cm, inst, time.time())

    assert 0.0 <= out["cpu_hours"] < 0.001  # resources x the time it has run
    assert any("no usable cpu_hours" in r.getMessage() for r in caplog.records)


def test_a_dimension_that_cannot_be_estimated_holds_its_last_value(caplog) -> None:
    inst = _inst(spending_limit={"llm_tokens": 5000.0})
    cm = _cm()
    inst.last_report = _report(llm_tokens=900)
    assert _CampaignInstance._spent_so_far(cm, inst, time.time())["llm_tokens"] == 900.0

    inst.last_report = _report(llm_tokens="many")
    with caplog.at_level("WARNING"):
        out = _CampaignInstance._spent_so_far(cm, inst, time.time())

    assert out["llm_tokens"] == 900.0  # not 0, and not absent
    assert any("no way to estimate" in r.getMessage() for r in caplog.records)


def test_nothing_usable_ever_reported_is_resources_x_elapsed() -> None:
    inst = _inst(spending_limit={"cpu_hours": 1.0})
    inst.last_report = _report(cpu_hours="n/a")
    out = _CampaignInstance._spent_so_far(_cm(), inst, time.time())
    assert 0.0 <= out["cpu_hours"] < 0.001
    assert "cpu_hours" not in inst.reported_spend


def test_an_unestimable_dimension_never_reported_stays_absent() -> None:
    inst = _inst(spending_limit={"llm_tokens": 5000.0})
    inst.last_report = _report(llm_tokens="many")
    out = _CampaignInstance._spent_so_far(_cm(), inst, time.time())
    assert "llm_tokens" not in out  # nothing to hold, nothing to estimate


def test_a_report_beats_telemetry_while_it_runs() -> None:
    """Same order as at completion: a workflow must not be cancelled on one
    source and charged on another."""
    inst = _inst(spending_limit={"cpu_hours": 1.0})
    cm = _cm()
    inst.last_report = _report(cpu_hours=0.08)
    _CampaignInstance._spent_so_far(cm, inst, time.time())

    cm._task_level.add(inst.wf_id)
    cm._task_usage[inst.wf_id] = {"cpu_hours": 0.01}
    out = _CampaignInstance._spent_so_far(cm, inst, time.time())
    assert out["cpu_hours"] == 0.08  # what it reported, not what was measured


def test_telemetry_is_used_when_it_reports_nothing() -> None:
    inst = _inst(spending_limit={"cpu_hours": 1.0})
    cm = _cm()
    cm._task_level.add(inst.wf_id)
    cm._task_usage[inst.wf_id] = {"cpu_hours": 0.01}
    out = _CampaignInstance._spent_so_far(cm, inst, time.time())
    assert out["cpu_hours"] == 0.01


# ── cpus_in_use / gpus_in_use are cleaned like the other numeric metrics ────


def test_resource_use_metrics_are_cleaned() -> None:
    report = _report(cpus_in_use="2.0", gpus_in_use=float("inf"))
    assert report.metrics["cpus_in_use"] == 2.0  # numeric string converted
    assert "gpus_in_use" not in report.metrics  # not finite, dropped


def test_a_broken_resource_use_metric_is_warned_about(caplog) -> None:
    with caplog.at_level("WARNING"):
        report = clean_report(
            WorkflowReport(wf_id="probe-cpus-in-use", score=1.0, metrics={"cpus_in_use": "two"})
        )
    assert "cpus_in_use" not in report.metrics
    assert any("cpus_in_use" in r.getMessage() for r in caplog.records)
