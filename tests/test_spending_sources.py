"""Where a workflow's spending figure comes from, and in what order.

The workflow's own report comes first: it knows what it spent, and on most
engines it is the only exact source there is, because charging from task events
needs the engine to put each task's requested resources on them and not every
backend does.  Then task telemetry, then resources x run time.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

from aucam._accounting import AccountingMixin
from aucam._finishing import FinishMixin


class _Finish:
    """Just enough state for the two reporting helpers."""

    SPEND_DISAGREEMENT = FinishMixin.SPEND_DISAGREEMENT
    _compare_spend_sources = FinishMixin._compare_spend_sources

    def __init__(self, measured: dict) -> None:
        self.name = "c"
        self._task_usage = {"wf-1": measured}


class _Acct:
    _note_no_task_resources = AccountingMixin._note_no_task_resources

    def __init__(self) -> None:
        self.name = "c"
        self._warned_no_task_resources = False


_INST = SimpleNamespace(wf_id="wf-1")


def _messages(caplog):
    return [r.getMessage() for r in caplog.records]


# ── A report that disagrees with what the tasks measured ──────────────────────


def test_a_material_disagreement_is_said(caplog):
    f = _Finish({"cpu_hours": 1.0})
    with caplog.at_level(logging.WARNING, logger="aucam.campaign"):
        f._compare_spend_sources(_INST, {"cpu_hours": 4.0})
    assert any("reports cpu_hours=4" in m for m in _messages(caplog))
    assert any("measured 1" in m for m in _messages(caplog))


def test_agreement_within_the_margin_is_quiet(caplog):
    f = _Finish({"cpu_hours": 1.0})
    with caplog.at_level(logging.WARNING, logger="aucam.campaign"):
        f._compare_spend_sources(_INST, {"cpu_hours": 1.1})  # 10 %
    assert not _messages(caplog)


def test_both_zero_is_quiet(caplog):
    f = _Finish({})
    with caplog.at_level(logging.WARNING, logger="aucam.campaign"):
        f._compare_spend_sources(_INST, {})
    assert not _messages(caplog)


def test_a_dimension_only_one_side_knows_is_said(caplog):
    """Reported nothing for GPUs while its tasks measured some, or the reverse."""
    f = _Finish({"gpu_hours": 2.0})
    with caplog.at_level(logging.WARNING, logger="aucam.campaign"):
        f._compare_spend_sources(_INST, {"cpu_hours": 1.0, "gpu_hours": 0.0})
    assert any("gpu_hours" in m for m in _messages(caplog))


# ── An engine whose task events carry no resources ────────────────────────────


def test_the_missing_resources_notice_is_said_once(caplog):
    a = _Acct()
    with caplog.at_level(logging.WARNING, logger="aucam.campaign"):
        for _ in range(5):
            a._note_no_task_resources()
    said = [m for m in _messages(caplog) if "carry no resources" in m]
    assert len(said) == 1
    assert "report their spending" in said[0]


def test_a_campaign_instance_starts_with_the_notice_unsaid():
    """The flag the notice needs is initialised: without it the telemetry
    subscriber raises AttributeError on its first untagged event."""
    from aucam.campaign import _CampaignInstance

    assert "_warned_no_task_resources" in _CampaignInstance.__init__.__code__.co_names
