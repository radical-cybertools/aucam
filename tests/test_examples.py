"""Smoke tests for the example campaigns (U3): each runs, and its overuse use
cases end with AuCaM cancelling the workflows that overspend or use more CPUs
than they were given.  ddsim_aucam needs the DeepDriveSim pipeline and is not
run here."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from aucam import CampaignController, CampaignManager

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "campaigns" / "demo_campaign"
HPC = ROOT / "campaigns" / "hpc_campaign"

pytestmark = pytest.mark.slow


def _demo_module():
    sys.path.insert(0, str(DEMO))
    try:
        spec = importlib.util.spec_from_file_location("demo_run_campaign", DEMO / "run_campaign.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(DEMO))


async def _run_demo(mod, spec, **engine_kw):
    """Run a demo spec on the demo's own engine."""
    flow = await mod.create_engine(**engine_kw)
    try:
        return await CampaignManager(flow).run(spec)
    finally:
        await flow.shutdown()


def test_demo_without_a_backend_it_names_is_refused():
    mod = _demo_module()
    with pytest.raises(ValueError, match="'analysis': Unknown backend 'local'"):
        asyncio.run(_run_demo(mod, mod.build_spec("demo"), missing_backend=True))


@pytest.mark.parametrize(
    "flags, check",
    [
        ({}, lambda o: o.budget_cancels == 0),
        # The overspending precise_sim needs ~1 s to pass its limit: run longer,
        # and do not let the score rule cancel it first.
        (
            {"overspend": True, "goal_analyses": 12, "cancel_threshold": 0.0},
            lambda o: o.budget_cancels >= 1,
        ),
        # --overcpu makes a workflow use twice the CPUs it was given.  AuCaM
        # no longer polices that -- the engine's backend places tasks -- so the
        # run completes and is charged as usual.
        ({"overcpu": True}, lambda o: sum(o.completed.values()) >= 1),
    ],
)
def test_demo_campaign(monkeypatch, flags, check):
    mod = _demo_module()
    # Only the analysis goal ends the run: a lucky perfect score could end it
    # before the overspending workflow passes its limit.
    monkeypatch.setattr(
        mod.ShowcaseController, "is_goal_reached", CampaignController.is_goal_reached
    )
    monkeypatch.setattr(mod.ShowcaseController, "goals", lambda self: [])
    spec = mod.build_spec("demo", **{"goal_analyses": 4, **flags})
    outcome = asyncio.run(asyncio.wait_for(_run_demo(mod, spec), timeout=120))
    assert outcome.exit_reason == "goals_satisfied"
    assert check(outcome), outcome


def test_demo_learns_how_much_each_sim_gets(monkeypatch, caplog):
    mod = _demo_module()
    monkeypatch.setattr(
        mod.ShowcaseController, "is_goal_reached", CampaignController.is_goal_reached
    )
    monkeypatch.setattr(mod.ShowcaseController, "goals", lambda self: [])
    spec = mod.build_spec(
        "demo", goal_analyses=8, policy=mod.make_policy("learn"), analysis_threshold=0.75
    )
    with caplog.at_level("INFO"):
        outcome = asyncio.run(asyncio.wait_for(_run_demo(mod, spec), timeout=120))
    assert outcome.exit_reason == "goals_satisfied"
    tried = {
        line.split("×")[1].split()[0] for line in caplog.text.splitlines() if "[LEARN]" in line
    }
    assert {"0.5", "1"} <= tried  # it tried smaller and default amounts


def _hpc(config: str, *extra: str, summary: str = "") -> dict[str, int]:
    # --summary "" by default: the config asks for the working directory,
    # which here is the campaign's own directory in the checkout, and a test
    # has no business leaving a file there.  Pass a tmp_path to exercise it.
    proc = subprocess.run(
        [
            sys.executable,
            "run_campaign.py",
            "--campaign-config",
            f"campaign_configs/{config}",
            "--summary",
            summary,
            *extra,
        ],
        cwd=HPC,
        capture_output=True,
        text=True,
        timeout=150,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-2000:]
    m = re.search(r"SUMMARY — exit=(\w+) .*?budget=(\d+)", out)
    assert m, out[-2000:]
    return {"exit": m.group(1), "budget": int(m.group(2))}


def test_hpc_campaign_runs(tmp_path):
    r = _hpc("campaign.yaml", summary=str(tmp_path))
    assert r["exit"] == "goals_satisfied"
    # The summary file is what a user reads when the log is lost: the config
    # asks for it, so the whole chain (YAML -> CampaignConfig -> CampaignSpec)
    # has to work, not just the flag.
    written = list(tmp_path.glob("*_summary.txt"))
    assert len(written) == 1, [p.name for p in tmp_path.iterdir()]
    text = written[0].read_text()
    assert "CAMPAIGN SUMMARY" in text
    assert f"exit             : {r['exit']}" in text


def test_hpc_campaign_overspending_workflows_are_cancelled():
    assert _hpc("campaign_overuse.yaml")["budget"] >= 1


def test_hpc_campaign_cpu_overuse_is_no_longer_cancelled():
    """The config still asks a workflow to use twice its CPUs.  AuCaM tracks the
    budget, not capacity, so that is the backend's business now.

    The run is no longer killed for it -- which means it runs to completion and
    is charged for what it spends, so this campaign now tends to reach its
    spending limit where it used to have the over-using workflow cut short.
    Either ending is correct; being cancelled for the CPUs is not, and that is
    what this asserts."""
    assert _hpc("campaign_overuse_cpus.yaml")["exit"] in ("goals_satisfied", "spending_limit")


def test_chained_workflows_run_in_the_controllers_order():
    path = DEMO / "chained_workflows.py"
    module_spec = importlib.util.spec_from_file_location("demo_chained_workflows", path)
    mod = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(mod)
    spec = mod.build_spec()
    outcome = asyncio.run(asyncio.wait_for(mod.run(spec), timeout=60))
    # The chain is one workflow with the highest priority; analyses are the lowest.
    assert spec.controller.finished == ["sim_then_analysis"] + ["sim"] * 3 + ["analysis"] * 3
    assert outcome.exit_reason == "goals_satisfied"


def test_demo_refine_adds_a_workflow_type_that_reaches_the_goal(monkeypatch):
    mod = _demo_module()

    # Without luck: every sim ends at 0.8, and what continues from there gets to 1.
    def steady(arm, steps, step_cpu_h, p_converge, start=0.5, **kw):
        async def sim(flow, reporter):
            score = 1.0 if start > 0.5 else 0.8
            await reporter.emit(score=score, metrics={"sim_score": score, "cpu_hours": 0.0001})

        return sim

    monkeypatch.setattr(mod, "make_sim", steady)
    monkeypatch.setattr(mod, "fast_sim", steady("fast", 1, 0.0, 1.0))
    monkeypatch.setattr(mod, "precise_sim", steady("precise", 1, 0.0, 1.0))
    spec = mod.build_spec("demo", refine=True)
    outcome = asyncio.run(asyncio.wait_for(_run_demo(mod, spec), timeout=60))
    assert outcome.exit_reason == "goals_satisfied"
    assert outcome.completed["refine_1"] >= 1
    assert outcome.summary["types_added"] == 1  # the later sims were no better


def test_demo_goal_is_met_by_the_sims_metric(monkeypatch):
    """The demo's Goal path end to end: the sims' own sim_score reaches the
    campaign's metric range and ends the run.  The threshold is lowered so the
    outcome does not depend on the random walk reaching 0.99."""
    mod = _demo_module()
    # Only the Goal ends this run, not the controller's own is_goal_reached().
    monkeypatch.setattr(
        mod.ShowcaseController, "is_goal_reached", CampaignController.is_goal_reached
    )
    goal = mod.Goal(name="quality", metric="sim_score", threshold=0.0, direction="maximize")
    monkeypatch.setattr(mod.ShowcaseController, "goals", lambda self: [goal])
    spec = mod.build_spec("demo", goal_analyses=4)
    outcome = asyncio.run(asyncio.wait_for(_run_demo(mod, spec), timeout=120))
    assert outcome.exit_reason == "goals_satisfied"


def test_demo_with_its_own_goal_ends_cleanly():
    """The demo exactly as shipped, with its real 0.99 goal: whether the random
    walk gets there is luck, so this only asserts the goal does not break the
    run — the failure it guards against is an exception in the goal path."""
    mod = _demo_module()
    spec = mod.build_spec("demo", goal_analyses=4)
    outcome = asyncio.run(asyncio.wait_for(_run_demo(mod, spec), timeout=120))
    assert outcome.exit_reason in {"goals_satisfied", "campaign_idle", "spending_limit"}


# ── Over Redis (RhapsodyRedisBackend, a command-line worker) ─────────────────
# Needs a redis-server on PATH and AUCAM_REDIS_TESTS=1 (opt-in: turn it on in
# CI once the fix for a report race over Redis has been merged).


def _redis_global_config(tmp_path: Path) -> str:
    server = shutil.which("redis-server")
    if server is None or os.environ.get("AUCAM_REDIS_TESTS") != "1":
        pytest.skip("needs redis-server on PATH and AUCAM_REDIS_TESTS=1")
    text = (HPC / "campaign_configs" / "global_redis.yaml").read_text()
    text = re.sub(r"(?m)^redis_server_path:.*$", f"redis_server_path: {server}", text)
    path = tmp_path / "global_redis.yaml"
    path.write_text(text)
    return str(path)


@pytest.mark.parametrize(
    "config, check",
    [
        ("campaign.yaml", lambda r: r["exit"] == "goals_satisfied"),
        ("campaign_overuse.yaml", lambda r: r["budget"] >= 1),
        (
            "campaign_overuse_cpus.yaml",
            lambda r: r["exit"] in ("goals_satisfied", "spending_limit"),
        ),
    ],
)
def test_hpc_campaign_over_redis(tmp_path, config, check):
    r = _hpc(config, "--global-config", _redis_global_config(tmp_path))
    assert check(r), r
