"""The campaigns' own code: what they save, how they go on, and how they end."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from aucam import (
    CampaignBudget,
    CampaignOutcome,
    CampaignSpec,
    SchedulingContext,
    WorkflowConfig,
    WorkflowResult,
)
from aucam.queue import QueueSnapshot
from aucam.types import LaunchRequest

from .engine import run_campaign
from .test_demo_and_ddsim_cpus import CAMPAIGNS, _load

# ── The exit code of run_campaign.py ──────────────────────────────────────────


def _outcome(reason: str, completed: int = 0, failed: int = 0) -> CampaignOutcome:
    return CampaignOutcome(
        campaign_name="c",
        completed={"sim": completed} if completed else {},
        cancelled={},
        failed={"sim": failed} if failed else {},
        elapsed_s=1.0,
        goal_reached=reason == "goals_satisfied",
        exit_reason=reason,
    )


@pytest.mark.parametrize("campaign", ["ddsim_aucam", "hpc_campaign", "impress_campaign"])
def test_exit_code(campaign) -> None:
    exit_code = _load(campaign, "run_campaign")._exit_code
    assert exit_code(_outcome("goals_satisfied", 3)) == 0
    assert exit_code(_outcome("spending_limit", 3, 1)) == 0
    assert exit_code(_outcome("campaign_idle", 3)) == 0
    assert exit_code(_outcome("spending_limit")) == 1  # nothing fitted the budget
    assert exit_code(_outcome("campaign_idle", 0, 72)) == 1
    assert exit_code(_outcome("consecutive_failures", 3, 3)) == 1
    assert exit_code(_outcome("signal", 3)) == 1


# ── impress: the policy's state ───────────────────────────────────────────────


def _result(wf_type: str, rc: int = 0) -> WorkflowResult:
    return WorkflowResult(f"c.{wf_type}.1", wf_type, rc, 1.0)


@pytest.mark.parametrize("name", ["bandit", "throughput", "even"])
def test_impress_saves_what_its_policy_learned(name) -> None:
    mod = _load("impress_campaign", "scheduler")

    def make():
        inner = mod.make_policy(name, reward_fn=lambda r: 1.0)
        return mod.RecordingPolicy(inner, lambda event: None)

    policy, request = make(), LaunchRequest.make("high")
    ctx = SchedulingContext({}, 2, 2, None, [], 0, "c")
    assert policy.select([request], ctx) == [request]
    policy.on_outcome(request, _result("high"))
    state = policy.state()
    assert state
    again = make()
    again.restore(state)
    assert again.state() == state


def test_the_even_split_counts_launches_not_selections() -> None:
    """A request that has to wait for budget is selected again on every try."""
    policy = _load("impress_campaign", "scheduler").make_policy("even", reward_fn=None)
    types = ["high", "marginal", "dead"]
    queue = [LaunchRequest.make(t) for t in types]

    def first(running: dict[str, int]) -> str:
        ctx = SchedulingContext(running, 1, 1, None, [], 0, "c")
        return policy.select(queue, ctx)[0].workflow_type

    for _ in range(10):  # selected ten times, never launched
        assert first({}) == "high"
    launched = []
    for _ in range(6):
        launched.append(first({}))
        policy.on_outcome(LaunchRequest.make(launched[-1]), _result(launched[-1]))
    assert launched == types * 2


# ── impress: a restart keeps what the goal counts ─────────────────────────────


def _restarted(make, *results):
    """A new controller with the state another had after these results."""
    old, new = make(), make()
    for result in results:
        old.on_complete(result)
    new.restore(json.loads(json.dumps(old.state())))  # as through a checkpoint
    clock = "elapsed_s"  # goes on while this test runs
    assert {**new.state(), clock: 0} == {**old.state(), clock: 0}
    return old, new


def test_impress_keeps_its_results_over_a_restart() -> None:
    mod = _load("impress_campaign", "controller")
    done = [
        WorkflowResult(f"c.high.{i}", "high", 0, 1.0, final_score=score)
        for i, score in enumerate((0.9, 0.0, 0.4))
    ]
    old, new = _restarted(lambda: mod.MultiArmController(["high", "dead"], goal_n=3), *done)
    assert old.results() == new.results() == 2
    assert not new.is_goal_reached()
    new.on_complete(done[0])
    assert new.is_goal_reached()

    one = [WorkflowResult("c.impress.1", "impress", 0, 1.0, final_score=0.5)]
    old, new = _restarted(mod.ImpressController, *one)
    assert new.get_summary() == old.get_summary()
    assert new.get_summary()["impress"]["n"] == 1

    # A checkpoint from before this was saved.
    new = mod.MultiArmController(["high"], goal_n=3)
    new.restore({"completed": {"high": 2}})
    assert new.results() == 0 and new.completed == {"high": 2}


def test_impress_keeps_its_designs_over_a_restart(monkeypatch) -> None:
    mod = _load("impress_campaign", "quality")
    monkeypatch.setattr(mod, "satisfying_designs", lambda metrics: metrics.get("n", 0))

    def make():
        return mod.QualityController(
            ["high", "dead"], bars={}, quality_bar=0.5, goal_n=4, no_design=1.0, patience=1.0
        )

    result = WorkflowResult(
        "c.high.1", "high", 0, 1.0, final_metrics={"n": 3}, spent={mod.DIM: 0.6}
    )
    old, new = _restarted(make, result)
    assert old.results() == new.results() == 3
    # What a design costs, which its stop rules compare with.
    assert new._reference_cost() == pytest.approx(0.2)


# ── impress: the goal counts every type ───────────────────────────────────────


def test_impress_goes_on_when_its_first_type_is_set_aside() -> None:
    """Results count across the types, so one that keeps failing ends nothing."""
    mod = _load("impress_campaign", "controller")

    async def fails(flow) -> None:
        raise RuntimeError("no such target")

    async def works(flow, reporter) -> None:
        await reporter.emit(score=0.5)

    def config(name: str, workflow) -> WorkflowConfig:
        return WorkflowConfig(name=name, workflow=workflow, spending_limit={"cpu_hours": 1.0})

    spec = CampaignSpec(
        name="impress",
        budget=CampaignBudget(2, 2),
        controller=mod.MultiArmController(["high", "marginal"], goal_n=12, in_flight_per_type=1),
        workflows=[config("high", fails), config("marginal", works)],
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
    )
    out = asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30))
    assert out.exit_reason == "goals_satisfied"
    assert out.completed["marginal"] >= 12


def test_impress_credits_results_of_every_type(monkeypatch) -> None:
    controller = _load("impress_campaign", "controller").MultiArmController(["high", "marginal"])

    def done(wf_type: str, score: float, rc: int = 0) -> float:
        return controller.progress(
            WorkflowResult(f"c.{wf_type}.1", wf_type, rc, 1.0, final_score=score)
        )

    assert done("high", 0.5) == done("marginal", 0.5) == 1.0
    assert done("high", 0.0) == done("marginal", 0.5, rc=1) == 0.0

    mod = _load("impress_campaign", "quality")
    monkeypatch.setattr(mod, "satisfying_designs", lambda metrics: metrics.get("n", 0))
    quality = mod.QualityController(
        ["high", "marginal"], bars={}, quality_bar=0.5, goal_n=4, no_design=1.0, patience=1.0
    )
    run = WorkflowResult("c.marginal.1", "marginal", 0, 1.0, final_metrics={"n": 3})
    assert quality.progress(run) == 3.0


def test_impress_telemetry_is_kept_over_a_restart(tmp_path) -> None:
    mod = _load("impress_campaign", "controller")
    path = tmp_path / "telemetry.jsonl"

    def make():
        return mod.MultiArmController(["high"], telemetry_path=str(path))

    def events() -> list[dict]:
        return [json.loads(line) for line in path.read_text().splitlines()]

    old = make()
    old._t0 -= 100.0  # it ran for 100 s
    old.record({"event": "before"})
    state = json.loads(json.dumps(old.state()))
    new = make()
    new.restore(state)
    new.record({"event": "after"})
    assert [e["event"] for e in events()] == ["before", "after"]
    assert events()[1]["t"] >= events()[0]["t"] >= 100.0  # one clock for both

    fresh = make()  # a campaign that starts from nothing replaces the file
    fresh.record({"event": "fresh"})
    assert [e["event"] for e in events()] == ["fresh"]


def test_impress_sets_up_its_log_before_it_writes_to_it(monkeypatch) -> None:
    mod = _load("impress_campaign", "run_campaign")
    seen: list[str] = []

    async def run(*a) -> int:
        return 0

    monkeypatch.setattr(mod, "run", run)
    monkeypatch.setattr(mod, "_setup_logging", lambda *a: seen.append("setup"))
    monkeypatch.setattr(mod.logger, "info", lambda *a: seen.append("line"))
    monkeypatch.setenv("IMPRESS_A_MOCK_SPREAD", "6")
    monkeypatch.setattr(sys, "argv", ["run_campaign.py", "--multi-arm"])
    monkeypatch.chdir(CAMPAIGNS / "impress_campaign")
    assert mod.main() == 0
    assert seen[0] == "setup" and "line" in seen


def test_the_even_split_covers_every_type_in_one_round() -> None:
    policy = _load("impress_campaign", "scheduler").make_policy("even", reward_fn=None)
    types = ["high", "marginal", "dead"]
    queue = [LaunchRequest.make(t) for t in types for _ in range(2)]

    def picked(slots: int, running: dict[str, int] | None = None) -> list[str]:
        ctx = SchedulingContext(running or {}, slots, 9, None, [], 0, "c")
        return [r.workflow_type for r in policy.select(queue, ctx)]

    assert picked(4) == ["high", "marginal", "dead", "high"]
    assert picked(3, {"high": 1}) == ["marginal", "dead"]
    assert sorted(picked(9)) == sorted(types * 2)


# ── A campaign whose runs all fail stops ──────────────────────────────────────


@pytest.mark.parametrize(
    "campaign",
    ["ddsim_aucam", "hpc_campaign", "impress_campaign", "rose_campaign", "impeccable_campaign"],
)
def test_every_campaign_config_stops_after_failures_in_a_row(campaign, monkeypatch) -> None:
    config = _load(campaign, "config")
    monkeypatch.setitem(sys.modules, config.__name__, config)  # its loader looks types up
    files = sorted((CAMPAIGNS / campaign / "campaign_configs").glob("campaign*.yaml"))
    assert files
    for path in files:
        assert (config.load_campaign(str(path)).max_consecutive_failures or 0) > 0, path.name


@pytest.mark.parametrize("path", sorted(CAMPAIGNS.glob("*/run_campaign.py")), ids=str)
def test_every_campaign_spec_sets_the_stop(path) -> None:
    source = path.read_text()
    assert source.count("return CampaignSpec(") + source.count("spec = CampaignSpec(") == (
        source.count("max_consecutive_failures=")
    )


# ── impeccable: times are compared on the seeds both arms finished ────────────


def test_impeccable_pairs_an_arm_only_with_seeds_it_finished(capsys) -> None:
    def run(time_s: float, met: bool = True, units: float = 100.0) -> dict:
        return {
            "impeccable": {
                "goal_met": met,
                "time_to_goal_s": time_s if met else None,
                "units_total": units,
            }
        }

    runs = {
        ("split", 4.0): {1: run(2.0), 2: run(2.0), 3: run(8.0, units=400.0)},
        # Twice as slow on both seeds it finished; seed 3 it did not.
        ("steer", 4.0): {1: run(4.0), 2: run(4.0), 3: run(0, met=False, units=400.0)},
        # Never ran seed 3: its units are compared on the two it has.
        ("rank0", 4.0): {1: run(2.0), 2: run(2.0)},
    }
    _load("impeccable_campaign", "summarize").paired(runs)
    rows = {line.split()[0]: line for line in capsys.readouterr().out.splitlines() if line}
    assert "2/3" in rows["steer"] and "2.00x" in rows["steer"] and "1.00x" in rows["steer"]
    assert rows["rank0"].count("1.00x") == 2


@pytest.mark.parametrize(
    "script", sorted(CAMPAIGNS.glob("*/delta_env_setup.sh")), ids=lambda p: p.parent.name
)
def test_delta_environments_hold_a_copy_of_python(script) -> None:
    """Dragon resolves links: with a linked Python its workers leave the environment."""
    made = [
        x.strip()
        for x in script.read_text().splitlines()
        if x.strip().startswith("python3 -m venv")
    ]
    assert made
    assert all("--copies" in x for x in made if "BOLTZ" not in x), made


# ── impress: how often a run is looked at ─────────────────────────────────────


@pytest.mark.parametrize(
    ("argv", "intervals"),
    [
        (["--multi-arm", "--ladder", "both"], (0.05, 0.1)),
        (["--multi-arm", "--quality-bar", "0.5"], (0.05, 0.1)),
        (["--multi-arm", "--ladder", "both", "--policy-interval-s", "0.03"], (0.05, 0.03)),
        (["--multi-arm"], (1.0, 5.0)),
    ],
)
def test_impress_polling_intervals(monkeypatch, argv, intervals) -> None:
    mod = _load("impress_campaign", "run_campaign")
    seen = []

    async def run(gcfg, ccfg, spec, args) -> int:
        seen.append((args.report_interval_s, ccfg.policy_interval_s))
        return 0

    monkeypatch.setattr(mod, "run", run)
    monkeypatch.setattr(mod, "_setup_logging", lambda *a: None)
    monkeypatch.setattr(sys, "argv", ["run_campaign.py", *argv])
    monkeypatch.chdir(CAMPAIGNS / "impress_campaign")
    assert mod.main() == 0
    assert seen == [intervals]


# ── impress: what the YAML sets for --spec ────────────────────────────────────


def test_impress_settings_replace_the_offer_only_if_given(tmp_path) -> None:
    config = _load("impress_campaign", "config")
    path = tmp_path / "c.yaml"
    path.write_text("workflows:\n  impress:\n    score_floor: 0.2\n")
    impress = config.load_campaign(path).workflows.impress
    assert impress.overrides() == {} and impress.score_floor == 0.2
    path.write_text("workflows:\n  impress:\n    spending_limit: {gpu_hours: 0.5}\n")
    impress = config.load_campaign(path).workflows.impress
    assert impress.overrides() == {"spending_limit": {"gpu_hours": 0.5}}


# ── rose: a validation without a verdict ──────────────────────────────────────


@pytest.fixture
def rose(monkeypatch):
    """The controller, with stand-ins for what needs the ROSE package."""
    workflows = ModuleType("workflows")
    workflows.labelled = lambda path: 10
    workflows.projected_floor = lambda history: None
    monkeypatch.setitem(sys.modules, "workflows", workflows)
    mod = _load("rose_campaign", "controller")
    cfg = SimpleNamespace(
        targets=[SimpleNamespace(name="t", mse_threshold=1e-3)],
        rose=SimpleNamespace(strategies=["a", "b"], workdir=lambda *parts: "/".join(parts)),
        budget=SimpleNamespace(capacity={"cpus": 4}),
        controller=SimpleNamespace(
            policy="controller",
            slice_iterations=[2],
            seconds_per_iteration=30,
            kill_after=6,
            kill_span=3.0,
            kill_margin=1.1,
            stricter_after_failed_validation=0.8,
        ),
    )
    return mod.SliceController(cfg)


def _obs(running: dict[str, str] | None = None, queued: dict[str, int] | None = None) -> dict:
    queued = queued or {}
    return {
        "wf_types": running or {},
        "live_reports": {},
        "queue_snapshot": QueueSnapshot(sum(queued.values()), {}, queued, 0.0),
    }


def _slice_done(controller, strategy: str, met: bool) -> None:
    metrics = {"criterion_met": met, "best_mse": 5e-4, "iteration": 2}
    wf_type = f"learn_t_{strategy}"
    controller.on_complete(WorkflowResult(f"c.{wf_type}.1", wf_type, 0, 1.0, final_metrics=metrics))


def test_rose_waits_for_a_validation_and_goes_on_without_one(rose) -> None:
    assert len(rose.decide(_obs()).launch_requests) == 2
    _slice_done(rose, "a", met=True)
    _slice_done(rose, "b", met=False)
    # The verdict is still to come, queued or running.
    assert not rose.decide(_obs(queued={"validate_t": 1})).launch_requests
    assert not rose.decide(_obs(running={"c.v.1": "validate_t"})).launch_requests
    # It crashed: no metrics, so nothing says whose validation it was.
    rose.on_complete(WorkflowResult("c.v.1", "validate_t", 1, 1.0))
    requests = rose.decide(_obs()).launch_requests
    assert sorted(r.workflow_type for r in requests) == ["learn_t_a", "learn_t_b"]
    assert requests[0].context["criterion"] is None  # not a failed validation: no stricter bar


def test_the_sweep_pins_the_report_interval_the_numbers_were_measured_at() -> None:
    """A --ladder run asks to be reported on every cycle; the sweep does not.

    Resolving the rung's quality bar in time to be seen also turns the report
    interval from 1.0 s into 0.05 s, which changes what the controller can see
    and so what the sweep measures. The published numbers were measured at 1.0,
    so the script passes that rather than inheriting a default.
    """
    mod = _load("impress_campaign", "run_campaign")
    gcfg, ccfg = mod.GlobalConfig(), mod.CampaignConfig()
    args = mod._build_parser(gcfg, ccfg).parse_args(
        ["--multi-arm", "--ladder", "both_cancel", "--policy-interval-s", "0.05"]
    )
    assert args.report_interval_s is None  # nothing passed: it would be inherited
    script = (CAMPAIGNS / "impress_campaign" / "run_experiments.sh").read_text()
    assert "--report-interval-s" in script
    assert 'REPORT_INTERVAL="${REPORT_INTERVAL:-1.0}"' in script


# ── The HPC campaign's sim throttle ──────────────────────────────────────────


def _sim_ctx(running: dict[str, int], history: list[WorkflowResult]) -> SchedulingContext:
    return SchedulingContext(running, 8, 8, None, history, 0, "c")


def _cancelled_sims(n: int = 8) -> list[WorkflowResult]:
    """Enough cancelled sims to put the throttle over its rate threshold."""
    return [_result("sim_worker", rc=-1) for _ in range(n)]


def test_the_sim_throttle_starts_one_sim_when_none_is_running() -> None:
    """The cap is 1, and nothing running is exactly when it has to hold."""
    rule = _load("hpc_campaign", "scheduler")._adr_rule
    sims = [LaunchRequest.make("sim_worker"), LaunchRequest.make("sim_worker_b")]
    others = [LaunchRequest.make("analysis_worker")]
    picked = rule(sims + others, _sim_ctx({}, _cancelled_sims()))
    assert picked is not None, "the throttle deferred to the bandit, which may pick several"
    assert [r.workflow_type for r in picked].count("sim_worker") <= 1
    assert sum(1 for r in picked if r.workflow_type.startswith("sim_worker")) == 1
    assert others[0] in picked, "non-sims are not held back"


def test_the_sim_throttle_holds_every_sim_while_one_runs() -> None:
    rule = _load("hpc_campaign", "scheduler")._adr_rule
    sims = [LaunchRequest.make("sim_worker")]
    others = [LaunchRequest.make("analysis_worker")]
    picked = rule(sims + others, _sim_ctx({"sim_worker": 1}, _cancelled_sims()))
    assert picked == others


def test_the_sim_throttle_defers_while_the_sims_are_healthy() -> None:
    rule = _load("hpc_campaign", "scheduler")._adr_rule
    sims = [LaunchRequest.make("sim_worker")]
    healthy = [_result("sim_worker") for _ in range(8)]
    assert rule(sims, _sim_ctx({}, healthy)) is None


# ── The HPC campaign after a restart ─────────────────────────────────────────


def test_the_hpc_campaign_does_not_wait_for_programs_it_cannot_hear() -> None:
    """Every run starts its own Redis or Dragon store.

    A program left over from the last run reports to the old one, so following it
    means waiting for reports that never come, with its budget held.
    """
    config = _load("hpc_campaign", "config")
    path = CAMPAIGNS / "hpc_campaign" / "campaign_configs" / "campaign_hpc.yaml"
    spec = _load("hpc_campaign", "run_campaign").build_spec(
        name="c", ccfg=config.load_campaign(path), use_cmd_worker=True
    )
    assert "cmd_sim_worker" in {w.name for w in spec.workflows}
    assert [w.name for w in spec.workflows if w.survives_restart] == []


# ── The command-line sim worker's spending look-ahead ───────────────────────


def test_the_cmd_sim_worker_counts_its_cpus_in_the_look_ahead() -> None:
    """A step costs its wall time x the CPUs held, as workflows.py charges it."""
    source = (CAMPAIGNS / "hpc_campaign" / "cmd_sim_worker.py").read_text()
    assert "cpus * sleep_s / 3600.0 > limit" in source
    assert "spent() + sleep_s / 3600.0" not in source, "the CPU count is missing again"


# ── The sweeps redraw their figures only from a full set of results ──────────

SWEEPS = {
    "rose": ("campaign-both", "{arm}-r{i}.json"),
    "impress": ("both", "{arm}-r{i}.json"),
    "impeccable": ("rank0", "{arm}-c8-s{i}.json"),
}


def _sweep(tmp_path, name: str, have: dict[str, int], **env) -> str:
    """Run a sweep script with a stub Python that runs nothing and says when it plots."""
    folder = tmp_path / name
    (folder / "results").mkdir(parents=True)
    shutil.copy(CAMPAIGNS / f"{name}_campaign" / "run_experiments.sh", folder)
    for arm, n in have.items():
        for i in range(1, n + 1):
            (folder / "results" / SWEEPS[name][1].format(arm=arm, i=i)).write_text("{}")
    stub = tmp_path / "python"
    stub.write_text('#!/bin/sh\ncase "$1" in plot_results.py) echo PLOTTED ;; esac\n')
    stub.chmod(0o755)
    done = subprocess.run(
        ["bash", str(folder / "run_experiments.sh")],
        env={
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "IMPECCABLE_DIR": str(tmp_path),
            "KEEP_RESULTS": "1",
            "REPEATS": "1",
            **env,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    return done.stdout + done.stderr


def _figure_arms(name: str) -> list[str]:
    script = (CAMPAIGNS / f"{name}_campaign" / "run_experiments.sh").read_text()
    line = next(x for x in script.splitlines() if x.startswith("FIGURE_ARMS="))
    return line.split('"')[1].split()


@pytest.mark.parametrize("name", SWEEPS)
def test_a_repeat_added_to_a_full_sweep_redraws(tmp_path, name) -> None:
    assert "PLOTTED" in _sweep(tmp_path, name, dict.fromkeys(_figure_arms(name), 3))


@pytest.mark.parametrize("name", SWEEPS)
def test_a_sweep_of_one_arm_does_not_redraw(tmp_path, name) -> None:
    arm = SWEEPS[name][0]
    out = _sweep(tmp_path, name, {arm: 5}, REPEATS="5", ARMS=arm)
    assert "PLOTTED" not in out
    assert "figures not redrawn" in out


@pytest.mark.parametrize("name", SWEEPS)
def test_figures_can_be_forced_and_refused(tmp_path, name) -> None:
    assert "PLOTTED" in _sweep(tmp_path / "a", name, {}, FIGURES="1")
    full = dict.fromkeys(_figure_arms(name), 3)
    assert "PLOTTED" not in _sweep(tmp_path / "b", name, full, FIGURES="0")


# ── impeccable: what --stage-cpus is ──────────────────────────────────────────


def test_impeccable_readme_makes_no_claim_about_capacity() -> None:
    """Nothing limits the CPUs the campaign uses at once, so no result is about them."""
    folder = CAMPAIGNS / "impeccable_campaign"
    readme = " ".join((folder / "README.md").read_text().split()).lower()
    for claim in ("whole allocation", "capacity", "cpu count", "at 2 cpus", "at 8 cpus"):
        assert claim not in readme, claim
    source = (folder / "run_campaign.py").read_text()
    assert '"--stage-cpus"' in source and '"--cpus"' in source  # the old name still works
