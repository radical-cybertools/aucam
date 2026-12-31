"""Regression tests for the problems of the sixth scan (the profiler's is in
test_fourth_scan.py, which had the first half of it)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import types
from types import SimpleNamespace

import pytest

from aucam import (
    Allocation,
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    Goal,
    LaunchPriority,
    LaunchRequest,
    PolicyResult,
    SchedulingContext,
    SizingContext,
    WorkflowConfig,
    WorkflowResult,
    _asyncflow,
)
from aucam.checkpoint import (
    CampaignCheckpoint,
    QueuedRequestRecord,
    checkpoint_path,
    write_checkpoint,
)
from aucam.queue import QueueSnapshot
from aucam.types import TelemetrySnapshot
from tests.engine import engine, run_campaign

from .test_demo_and_ddsim_cpus import CAMPAIGNS, _load


def _type(name: str, fn, **kw) -> WorkflowConfig:
    kw.setdefault("spending_limit", {"cpu_hours": 0.01})
    kw.setdefault("resources", {"cpus": 1})
    return WorkflowConfig(name=name, workflow=fn, **kw)


def _run(spec: CampaignSpec, timeout: float = 20.0):
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout))


async def _ok(flow, reporter) -> None:
    await asyncio.sleep(0.02)
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.001})


# ── A reserved request that can never fit does not hold the others for good ──


def test_a_reserved_request_that_cannot_fit_lets_the_others_run() -> None:
    async def big(flow, reporter) -> None:
        await asyncio.sleep(0.02)
        await reporter.emit(metrics={"cpu_hours": 0.001, "llm_tokens": 40})

    async def small(flow, reporter) -> None:
        await asyncio.sleep(0.2)
        await reporter.emit(metrics={"cpu_hours": 0.001, "llm_tokens": 1})

    class Once(CampaignController):
        asked = False

        def decide(self, obs):
            if self.asked:
                return PolicyResult()
            self.asked = True
            low, high = LaunchPriority.LOW, LaunchPriority.HIGH
            return PolicyResult(
                launch_requests=[LaunchRequest.make("small", low) for _ in range(4)]
                + [LaunchRequest.make("big", high) for _ in range(3)]
            )

    out = _run(
        CampaignSpec(
            name="r",
            budget=CampaignBudget(2, 2, spending={"cpu_hours": 1.0, "llm_tokens": 100}),
            controller=Once(),
            workflows=[
                # learn=False and a limit that does not name llm_tokens: its size
                # always "fits", and only the ledger says that it does not.
                _type("big", big, learn=False, launch_on_start=False),
                _type(
                    "small",
                    small,
                    launch_on_start=False,
                    spending_limit={"cpu_hours": 0.01, "llm_tokens": 2},
                ),
            ],
            min_cost_samples=1,
            reserve_after_s=0.05,
            policy_interval_s=0.05,
            idle_exit_s=0.5,
        )
    )
    assert out.exit_reason == "spending_limit"
    assert out.completed == {"big": 2, "small": 4}


# ── A restored campaign asks its controller before it ends for being idle ────


def test_a_restart_is_not_idle_before_the_first_decision(tmp_path) -> None:
    class Adds(CampaignController):
        def decide(self, obs):
            return PolicyResult(add_workflows=[_type("new", _ok, launch_on_start=False)])

    write_checkpoint(
        checkpoint_path(str(tmp_path), "i"),
        CampaignCheckpoint(
            campaign_name="i",
            policy_cycles=5,
            added_workflows=["new"],
            queue=[QueuedRequestRecord("new", "NORMAL", 0.0, {}, "controller")],
        ),
    )
    out = _run(
        CampaignSpec(
            name="i",
            budget=CampaignBudget(1, 1),
            controller=Adds(),
            workflows=[_type("w", _ok, launch_on_start=False)],
            policy_interval_s=3.0,  # longer than the scheduler's own 2 s wait
            idle_exit_s=0.1,
            checkpoint_dir=str(tmp_path),
        )
    )
    # Adds() does not count: the workflow ran if anything was spent.
    assert out.spent.get("cpu_hours"), "the restored request was dropped"


# ── A goal that is met needs its type no more ────────────────────────────────


class _TwoGoals(CampaignController):
    def goals(self):
        return [Goal("quality", "q", 6, "maximize", workflows=("other",))]


def _breaks_after(n: int):
    runs = 0

    async def fn(flow, reporter) -> None:
        nonlocal runs
        runs += 1
        if runs > n:
            raise RuntimeError("no such backend")
        await _ok(flow, reporter)

    return fn


def _improves():
    runs = 0

    async def fn(flow, reporter) -> None:
        nonlocal runs
        runs += 1
        await asyncio.sleep(0.1)
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.001, "q": runs})

    return fn


@pytest.mark.parametrize(
    ("works", "reason"), [(2, "goals_satisfied"), (1, "goal_type_quarantined")]
)
def test_only_an_unmet_count_ends_the_campaign_with_its_type(works, reason) -> None:
    out = _run(
        CampaignSpec(
            name="g",
            budget=CampaignBudget(4, 2),
            controller=_TwoGoals(launch=["sim", "other"], goal_type="sim", goal_n=2),
            workflows=[
                _type("sim", _breaks_after(works), max_running=1),
                _type("other", _improves()),
            ],
            policy_interval_s=0.05,
        )
    )
    assert "sim" in out.quarantined
    assert out.exit_reason == reason


def test_a_met_goal_object_does_not_end_the_campaign_with_its_type() -> None:
    class Both(CampaignController):
        def goals(self):
            return [
                Goal("first", "score", 1.0, "maximize", workflows=("sim",)),
                Goal("quality", "q", 6, "maximize", workflows=("other",)),
            ]

    out = _run(
        CampaignSpec(
            name="g",
            budget=CampaignBudget(4, 2),
            controller=Both(launch=["sim", "other"]),
            workflows=[
                _type("sim", _breaks_after(1), max_running=1),
                _type("other", _improves()),
            ],
            policy_interval_s=0.05,
        )
    )
    assert "sim" in out.quarantined
    assert out.exit_reason == "goals_satisfied"


def test_the_run_that_reaches_the_goal_may_be_uncharged() -> None:
    async def silent(flow) -> None:
        await asyncio.sleep(0.02)

    out = _run(
        CampaignSpec(
            name="u",
            budget=CampaignBudget(1, 1, spending={"cpu_hours": 1.0}),
            controller=CampaignController(goal_type="sim", goal_n=1),
            workflows=[
                _type("sim", silent, resources={}),
                _type("other", _ok, launch_on_start=False),
            ],
            policy_interval_s=0.05,
        )
    )
    assert "sim" in out.quarantined
    assert out.exit_reason == "goals_satisfied"


# ── stop() while run() is still starting telemetry ───────────────────────────


def test_stop_while_telemetry_starts(monkeypatch) -> None:
    starting = asyncio.Event()

    async def slow_start(*a, **kw):
        starting.set()
        await asyncio.sleep(0.1)
        return None

    monkeypatch.setattr(_asyncflow, "start_telemetry", slow_start)

    async def go():
        async with engine() as flow:
            cm = CampaignManager(flow, enable_telemetry=True)
            spec = CampaignSpec(
                name="t",
                budget=CampaignBudget(1, 1),
                controller=CampaignController(goal_type="w", goal_n=1),
                workflows=[_type("w", _ok)],
                policy_interval_s=0.05,
            )
            run = asyncio.create_task(cm.run(spec))
            await starting.wait()
            cm.stop()
            first = await asyncio.wait_for(run, 10)
            return first, await asyncio.wait_for(cm.run(spec), 10)

    stopped, after = asyncio.run(go())
    assert stopped.exit_reason == "signal"
    assert not stopped.completed
    assert after.exit_reason == "goals_satisfied", "the stop outlived the run it was for"


def test_a_cancel_that_comes_with_the_event_is_not_lost() -> None:
    from aucam.campaign import _wait_for_event

    async def go(ticks: int) -> bool | None:
        event = asyncio.Event()
        task = asyncio.create_task(_wait_for_event(event, 5.0))
        await asyncio.sleep(0.01)
        event.set()
        for _ in range(ticks):
            await asyncio.sleep(0)
        if task.done():
            return None  # it returned before the cancel: nothing to lose
        task.cancel()
        await asyncio.wait({task})
        return task.cancelled()

    outcomes = [asyncio.run(go(ticks)) for ticks in range(4)]
    assert outcomes[0] is True
    assert False not in outcomes


# ── IMPRESS: --wall-hours sets a budget with --spec too ──────────────────────


@pytest.fixture
def impress(monkeypatch):
    aucam_side = types.ModuleType("impress_a.integrations.aucam")
    aucam_side.reward_fn = lambda result: 0.0
    aucam_side.workflow_config = lambda spec, name, **kw: _type(name, _ok)
    for name in ("impress_a", "impress_a.integrations"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, aucam_side.__name__, aucam_side)
    return _load("impress_campaign", "run_campaign")


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], {"cpu_hours": 10.0, "gpu_hours": 10.0}),
        (["--wall-hours", "2"], {"cpu_hours": 16.0, "gpu_hours": 4.0}),
        (["--wall-hours", "2", "--spending-gpu-hours", "1"], {"cpu_hours": 16.0, "gpu_hours": 1.0}),
        (["--spending-gpu-hours", "0"], {"cpu_hours": 10.0, "gpu_hours": 0.0}),
    ],
)
def test_impress_single_spec_always_has_its_budget(
    impress, monkeypatch, tmp_path, args, expected
) -> None:
    config = tmp_path / "campaign.yaml"
    config.write_text(
        "budget:\n  capacity: {cpus: 8, gpus: 2}\n"
        "  spending: {cpu_hours: 10.0, gpu_hours: 10.0}\n  on_limit: finish\n"
    )
    built = []

    async def run(gcfg, ccfg, spec_path, _args) -> int:
        built.append(impress.build_spec(name="x", spec_path=spec_path, ccfg=ccfg))
        return 0

    monkeypatch.setattr(impress, "run", run)
    monkeypatch.setattr(impress, "_setup_logging", lambda *a: None)
    monkeypatch.setattr(
        sys, "argv", ["run_campaign.py", "--spec", "x", "--campaign-config", str(config), *args]
    )
    assert impress.main() == 0
    assert built[0].budget.spending == expected
    assert built[0].budget.on_limit == "finish"


def test_impress_a_configured_limit_caps_the_allocation(impress) -> None:
    budget = SimpleNamespace(
        capacity={"cpus": 8, "gpus": 2}, wall_hours=2.0, spending={"gpu_hours": 1.0}
    )
    assert impress._spending_for(budget) == {"cpu_hours": 16.0, "gpu_hours": 1.0}


# ── ROSE: a slice's limit is the controller's, whatever the type has learned ─


def test_rose_slices_ask_for_their_exact_limit(monkeypatch) -> None:
    learners = SimpleNamespace(labelled=lambda path: 0, projected_floor=lambda history: None)
    monkeypatch.setitem(sys.modules, "workflows", learners)
    ccfg = SimpleNamespace(
        targets=[SimpleNamespace(name="front", mse_threshold=0.0005)],
        rose=SimpleNamespace(strategies=["random", "qbc"]),
        budget=SimpleNamespace(capacity={"cpus": 6}),
        controller=SimpleNamespace(
            policy="bandit", slice_iterations=[2, 3], seconds_per_iteration=30.0
        ),
    )
    ctrl = _load("rose_campaign", "controller").SliceController(ccfg)
    obs = {"queue_snapshot": QueueSnapshot(0, {}, {}, 0.0), "wf_types": {}}
    requests = ctrl.decide(obs).launch_requests
    assert requests
    policy = _load("rose_campaign", "ranked_bandit").RankedBanditPolicy()
    for req in requests:
        asked = Allocation(dict(req.spending_limit), dict(req.resources))
        ctx = SizingContext(
            proposal=asked,
            requested=asked,
            start=Allocation(),
            learned_cost={"cpu_hours": 100.0},
            remaining={},
            queued=1,
        )
        assert policy.size(req, ctx).spending_limit == pytest.approx(req.spending_limit)


# ── The backpressure rule: one sim at a time ─────────────────────────────────


@pytest.mark.parametrize("running", [0, 1])
def test_the_demo_s_backpressure_starts_at_most_one_sim(running) -> None:
    policy = _load("demo_campaign", "scheduler").make_policy("adr")
    ctx = SchedulingContext(
        running_by_type={"fast_sim": running} if running else {},
        max_concurrency=4,
        max_concurrency_per_type=2,
        telemetry=TelemetrySnapshot(),
        history=[WorkflowResult(f"c.fast_sim.{i}", "fast_sim", -1, 1.0) for i in range(5)],
        policy_cycles=1,
        campaign_name="c",
    )
    sims = ("fast_sim", "precise_sim")
    queued = [LaunchRequest.make(t) for t in (*sims, *sims, "analysis")]
    chosen = [r.workflow_type for r in policy.select(queued, ctx)]
    assert chosen == (["analysis"] if running else ["analysis", "fast_sim"])


# ── ddsim_aucam: a batch job never creates the environment ───────────────────


def test_sourcing_the_ddsim_setup_creates_nothing(tmp_path) -> None:
    (tmp_path / "DeepDriveSim").mkdir()
    script = CAMPAIGNS / "ddsim_aucam" / "delta_env_setup.sh"
    out = subprocess.run(
        [
            "bash",
            "-c",
            f"set -euo pipefail; module() {{ echo CREATING; exit 9; }}; source {script}; echo returned",
        ],
        env={"PATH": "/usr/bin:/bin", "WORK_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "returned" in out.stdout and "CREATING" not in out.stdout


# ── IMPECCABLE: a restart keeps the funnel ───────────────────────────────────


@pytest.fixture
def impeccable(monkeypatch):
    """controller.py on a funnel whose mini-app is stubbed: what is tested is
    this campaign's own bookkeeping, not the workload's numbers."""

    class TargetState:
        def __init__(self, t, seed, cfg) -> None:
            self.budget_left, self.next_batch = cfg.budget, 0
            for name in ("screened", "docked", "docks", "dock_exh", "cg", "rounds", "fg"):
                setattr(self, name, {})

    chem = types.ModuleType("impeccable.chem")
    rng = types.ModuleType("impeccable.rng")
    rng.mix = lambda seed, t: seed + t
    state = types.ModuleType("impeccable.state")
    state.JobState, state.TargetState = object, TargetState
    pkg = types.ModuleType("impeccable")
    pkg.chem, pkg.rng, pkg.state = chem, rng, state
    for mod in (pkg, chem, rng, state):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    module = _load("impeccable_campaign", "controller")

    def make(seed: int = 1):
        cfg = SimpleNamespace(seed=seed, targets=2, budget=120.0)
        funnel = module.Funnel(cfg)
        funnel.p_lead = lambda t, cid, fg=None: 0.5
        return module.ImpeccableController(funnel)

    return make


def _observe(ctrl, reports=None, queued=None, running=None):
    reports = {k: SimpleNamespace(metrics=m) for k, m in (reports or {}).items()}
    return ctrl.observe(
        queue_snapshot=QueueSnapshot(0, {}, queued or {}, 0.0),
        budget={},
        running=running or {},
        live_reports=reports,
    )


def test_impeccable_goes_on_where_it_stopped(impeccable) -> None:
    ctrl, res = impeccable(), PolicyResult()
    f = ctrl.funnel
    f.start_clock()
    f.charge(0, 30.0)
    f.targets[0].screened["c1"] = -8.0
    f.targets[1].cg["c2"] = [-9.0, -9.5]
    f.leads["0:c1"] = {"target": 0, "cid": "c1", "t": 1.0, "units": 30.0}
    ctrl._launch(res, 1, "fg", ["c2"])  # reports, then the shutdown cancels it
    ctrl.in_fg[(1, "c2")] = 0.5
    ctrl._launch(res, 1, "cg", ["c3"])  # still queued
    _observe(ctrl, {"w.fg.1": {"target": 1, "stage": "fg", "compounds": ["c2"]}})
    before = json.loads(json.dumps(ctrl.state()))
    fg = {"target": 1, "stage": "fg", "compounds": ["c2"]}
    ctrl.on_complete(WorkflowResult("w.fg.1", "fg", -1, 1.0, final_metrics=fg))
    after = json.loads(json.dumps(ctrl.state()))

    for saved in (before, after):  # after a crash, and after a signal
        again = impeccable()
        again.restore(saved)
        g = again.funnel
        assert g.units_used == 30.0
        assert g.has_lead(0) and not g.goal_met()
        assert g.targets[0].screened == {"c1": -8.0}
        assert g.targets[1].cg == {"c2": [-9.0, -9.5]}
        assert g.claimed[(1, "fg")] == {"c2"}
        assert g.t0 is not None
        # Both are queued again by AuCaM, so neither is asked for twice.
        assert (1, "c2") in again.in_fg
        obs = _observe(again, queued={"fg": 1, "cg": 1})
        assert again._busy(obs) == {(1, "fg"): 1, (1, "cg"): 1}


def test_impeccable_does_not_wait_for_what_is_not_coming(impeccable) -> None:
    ctrl = impeccable()
    ctrl._launch(PolicyResult(), 0, "fg", ["c1"])
    ctrl.in_fg[(0, "c1")] = 0.5
    assert ctrl._busy(_observe(ctrl, queued={"fg": 1})) == {(0, "fg"): 1}
    # It failed before its first report, or AuCaM dropped the request.
    assert ctrl._busy(_observe(ctrl)) == {}
    assert not ctrl.in_fg


def test_impeccable_refuses_another_workload_s_checkpoint(impeccable) -> None:
    with pytest.raises(ValueError, match="another workload"):
        impeccable(seed=2).restore(impeccable(seed=1).state())
