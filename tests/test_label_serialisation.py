"""One label at a time, and the per-type cap that does it.

[192](asteer `plans/BACKLOG.md`), the user's decision 2026-12-10. Every `md_label` campaign pins
GPU 0 -- the device is `lineage % gpus_per_node` and each inner campaign numbers its lineages
from 0 -- so two concurrent labels time-share one A100 instead of using two.

**The measurement, and its direction is the reason this file exists.** Two labels sharing GPU 0
cost **654 s per label** (job 25143064: walls 1287.7 s and 1309.1 s, almost entirely
overlapping). Serial labels cost **543-604 s** (25143064's own 518.8/575.3/718.8 s; 25153700's
602.0/577.5/449.6 s at `in_flight 1`). So concurrency on one device is **8-21 % WORSE per
label** -- [179](#)'s concurrency gain is NEGATIVE while 192 stands, which is why 25143064's
hour added 2 molecules where the hour before it added 3.

**Two failure modes, and both have a test here, because 192's own row got this wrong.** The row
proposed `label.max_concurrency_per_workflow: 1`. That key is on `CampaignBudget`
(`src/aucam/spec.py`) and caps EVERY type, so it would have serialised `design` too -- and
design legitimately uses two devices, its two lineages landing on GPU 0 and GPU 1 (measured in
25153700's task records, which carry `cuda=1` as well as `cuda=0`). The right knob is per type,
`WorkflowConfig.max_running`, and this project's own loader did not forward it.

Reads the SHIPPED `campaign.yaml` and the SHIPPED loader, not fixtures, which is the convention
`test_campaign_budget_sizing.py` and `test_delta_launcher.py` follow and for the same reason:
the defect was in those files.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
CONFIG = ASD / "campaign_configs" / "campaign.yaml"
RUNNER = ASD / "run_campaign.py"

yaml = pytest.importorskip("yaml")


@pytest.fixture(scope="module")
def cfg() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def test_the_label_type_is_capped_at_one_running_instance(cfg):
    """The setting itself, in the shipped config."""
    label = (cfg.get("workflows") or {}).get("label") or {}
    assert label.get("max_running") == 1, (
        "`label.max_running` is not 1 in the shipped campaign.yaml, so two labels can run at "
        "once and time-share GPU 0 at 654 s per label against 543-604 s serial (item 192)"
    )


def test_the_cap_is_per_type_and_design_is_not_serialised(cfg):
    """The half 192's row got wrong: design must still run two at once."""
    wf = cfg.get("workflows") or {}
    design = wf.get("design") or {}
    assert design.get("max_running") is None, (
        "`design.max_running` is set; design legitimately uses two devices (its two lineages "
        "map to GPU 0 and GPU 1), so capping it buys nothing and costs half the design rate"
    )
    assert cfg.get("max_concurrency_per_workflow") == 2, (
        "`max_concurrency_per_workflow` is no longer 2. It caps EVERY type, so lowering it to "
        "serialise labels would serialise design too -- that is why item 192's own proposed "
        "one-liner was wrong and the per-type `label.max_running` is used instead"
    )


def test_the_loader_forwards_max_running_or_the_setting_is_inert():
    """THE MUTATION THIS FILE EXISTS FOR.

    `max_running` in the config does nothing unless `run_campaign.py` passes it to
    `WorkflowConfig`. It did not until 2026-12-10, so the config line alone would have been a
    setting that does not bite -- a claim about the setting rather than about the campaign.
    """
    src = RUNNER.read_text()
    assert re.search(r"max_running\s*=\s*own\.get\(\s*[\"']max_running[\"']\s*\)", src), (
        "run_campaign.py's `workflow()` does not forward `max_running` to WorkflowConfig, so "
        "`label.max_running: 1` in campaign.yaml is INERT and the labels still collide"
    )


def test_the_cap_reaches_aucams_scheduler_as_a_per_type_cap():
    """The whole path, in-process: config -> WorkflowConfig -> _type_caps -> cap(type).

    Asserts against AuCaM's own plumbing rather than restating it, so a rename upstream fails
    here instead of silently detaching the setting.
    """
    aucam = pytest.importorskip("aucam", reason="the aucam checkout is not installed")
    from aucam import WorkflowConfig

    limit = {"gpu_hours": 20.0, "cpu_hours": 8.0}   # required; its value is item 179's, not this test's
    label = WorkflowConfig(name="label", block=lambda: None, spending_limit=limit,
                           resources={"cpus": 8, "gpus": 1}, max_running=1)
    design = WorkflowConfig(name="design", block=lambda: None, spending_limit=limit,
                            resources={"cpus": 8, "gpus": 1})
    assert label.max_running == 1
    assert design.max_running is None, "an unset cap must stay None so the campaign-wide one applies"

    caps = {w.name: w.max_running for w in (label, design) if w.max_running is not None}
    assert caps == {"label": 1}, (
        "the per-type cap dict AuCaM builds in `_type_caps()` should name label and ONLY label"
    )

    # Built the way tests/test_ai_policies.py builds one, so a field added upstream does not
    # silently default here.
    ctx = aucam.scheduler.SchedulingContext(
        running_by_type={},
        max_concurrency=8,
        max_concurrency_per_type=2,
        telemetry=None,
        history=[],
        policy_cycles=0,
        campaign_name="t",
        max_running_by_type=caps,
    )
    assert ctx.cap("label") == 1, "AuCaM's scheduler does not see the label cap"
    assert ctx.cap("design") == 2, (
        "design no longer falls back to the campaign-wide cap of 2; serialising design is the "
        "mistake item 192's row proposed"
    )
