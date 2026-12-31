"""Regression tests for the problems of the fourth scan."""

from __future__ import annotations

import asyncio
import logging
import threading
import time

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignManager,
    CampaignSpec,
    Goal,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowDependency,
    WorkflowReport,
)

from .engine import engine, run_campaign


async def quick(flow, reporter) -> None:
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.01})


def _type(name: str, workflow=quick, **kw) -> WorkflowConfig:
    kw = {
        "spending_limit": {"cpu_hours": 0.5},
        "resources": {"cpus": 1},
        "learn": False,
        **kw,
    }
    return WorkflowConfig(name=name, workflow=workflow, **kw)


def _run(spec):
    return asyncio.run(asyncio.wait_for(run_campaign(spec), 30))


# ── F2: a type nothing can unlock, and a goal that needs it ─────────────────


async def broken(flow, context: dict) -> None:
    """Fails the way a bad backend name does: at once, having produced nothing."""
    raise RuntimeError("no such backend: 'gpu'")


class Asker(CampaignController):
    """Keeps asking for a type, then stops so the campaign can idle."""

    def __init__(self, wf_type: str, rounds: int = 6, **kw) -> None:
        super().__init__(**kw)
        self.wf_type = wf_type
        self.rounds = rounds
        self.asked = 0

    def decide(self, obs: dict) -> PolicyResult:
        result = super().decide(obs)
        if self.asked < self.rounds and not sum(obs.get("running", {}).values()):
            self.asked += 1
            result.launch_requests.append(LaunchRequest.make(self.wf_type))
        return result


def _chain_spec(controller, **kw) -> CampaignSpec:
    """a -> b -> d, where a fails and is set aside."""
    return CampaignSpec(
        name="chain",
        budget=CampaignBudget(4, 4, spending={"cpu_hours": 10.0}),
        controller=controller,
        workflows=[
            _type("a", broken, launch_on_start=False),
            _type("b", launch_on_start=False),
            _type("d", launch_on_start=False),
        ],
        dependencies=[
            WorkflowDependency(source="a", target="b"),
            WorkflowDependency(source="b", target="d"),
        ],
        policy_interval_s=0.01,
        idle_exit_s=0.6,
        shutdown_timeout_s=5.0,
        **kw,
    )


def test_stranding_follows_the_whole_chain() -> None:
    out = _run(_chain_spec(Asker("a")))
    assert "a" in out.quarantined
    # b has no source left, and d's only source is b.
    assert "b" in out.stranded, out.stranded
    assert "d" in out.stranded, out.stranded


def test_a_goal_on_a_stranded_type_ends_the_campaign() -> None:
    out = _run(_chain_spec(Asker("a", goal_type="b", goal_n=1)))
    assert out.exit_reason == "goal_type_quarantined"
    assert not out.goal_reached


def test_a_goal_on_a_type_further_down_the_chain_ends_it_too() -> None:
    out = _run(_chain_spec(Asker("a", goal_type="d", goal_n=1)))
    assert out.exit_reason == "goal_type_quarantined"


def test_a_goal_object_on_a_stranded_type_ends_the_campaign() -> None:
    class AsksWithGoal(Asker):
        def goals(self) -> list[Goal]:
            return [
                Goal(
                    "b-done",
                    metric="score",
                    threshold=0.0,
                    direction="maximize",
                    count=1,
                    workflows=["b"],
                )
            ]

    out = _run(_chain_spec(AsksWithGoal("a")))
    assert out.exit_reason == "goal_type_quarantined"


# ── F3: a report cleaned by a remote backend is still counted ───────────────


def test_a_remote_backend_still_reports_what_it_had_to_fix() -> None:
    problems: list[str] = []
    report = WorkflowReport.from_dict(
        {"wf_id": "w", "score": 1.0, "metrics": {"cpu_hours": "lots"}},
        "w",
        problems,
    )
    # from_dict cleans on the way in, so what it fixed has to travel with it:
    # the campaign's own clean_report() would find nothing left.
    assert problems, "from_dict reported nothing it had to fix"
    assert report.cleaned_fields == problems


class _Remote:
    """A backend that stores reports as data, as Redis and Dragon do."""

    def __init__(self, raw: dict) -> None:
        self.raw = raw

    def endpoint(self) -> str:
        return "host:1"

    def make_reporter(self, wf_id: str):
        from aucam import LocalDictBackend

        return LocalDictBackend().make_reporter(wf_id)

    async def write_signal(self, wf_id, decision) -> None: ...

    async def poll_signal(self, wf_id):
        return None

    async def clear_signal(self, wf_id) -> None: ...

    async def get_report(self, wf_id):
        return WorkflowReport.from_dict({"wf_id": wf_id, **self.raw}, wf_id)

    async def delete_report(self, wf_id) -> None: ...


async def slow(flow, reporter) -> None:
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.01})
    await asyncio.sleep(0.4)  # still running when the campaign polls it


def test_a_bad_field_from_a_remote_backend_is_counted_once() -> None:
    """The backend rebuilds the report on every poll; the count is per workflow."""
    spec = CampaignSpec(
        name="rep",
        budget=CampaignBudget(1, 1, spending={"cpu_hours": 5.0}),
        controller=CampaignController(launch=["w"], goal_type="w", goal_n=1),
        data_backend=_Remote({"score": 1.0, "metrics": {"cpu_hours": "lots"}}),
        workflows=[_type("w", slow, cost_rate={"cpu_hours": 1.0})],
        policy_interval_s=0.02,
        idle_exit_s=0.5,
        shutdown_timeout_s=2.0,
    )
    out = _run(spec)
    issues = out.report_issues.get("w", {})
    assert issues, "a bad metric from a remote backend was not counted"
    assert all(n == 1 for n in issues.values()), issues


# ── F5: the first CPU reading is a baseline, not a measurement ──────────────


def test_no_profiler_reports_its_first_reading(monkeypatch) -> None:
    """psutil has one baseline per thread, and every profiler samples in a new one."""
    psutil = pytest.importorskip("psutil")
    from aucam import TaskProfiler

    seen = threading.local()

    def cpu_percent() -> float:
        first = not getattr(seen, "called", False)
        seen.called = True
        return 0.0 if first else 80.0

    monkeypatch.setattr(psutil, "cpu_percent", cpu_percent)
    for _ in range(3):
        with TaskProfiler(interval=0.02) as prof:
            time.sleep(0.1)
        assert prof.metrics["n_samples"] >= 1
        assert prof.metrics["cpu_percent_avg"] == 80.0
        with TaskProfiler(interval=10.0) as prof:  # over before the first sample
            time.sleep(0.15)
            assert prof.metrics["cpu_percent_avg"] == 80.0  # read inside the block
        assert prof.metrics["n_samples"] == 0
        assert prof.metrics["cpu_percent_avg"] == 80.0


# ── F6: stop() before the campaign could name a reason ─────────────────────


@pytest.mark.parametrize("delay", [0.0, 0.001])
def test_stop_right_after_run_still_ends_with_signal(delay) -> None:
    spec = CampaignSpec(
        name="s",
        budget=CampaignBudget(1, 1, spending={"cpu_hours": 1.0}),
        controller=CampaignController(launch=["w"], goal_type="w", goal_n=50),
        workflows=[_type("w")],
        policy_interval_s=0.05,
        idle_exit_s=0.5,
        shutdown_timeout_s=2.0,
    )

    async def main() -> str:
        async with engine() as flow:
            cm = CampaignManager(flow)
            task = asyncio.create_task(cm.run(spec))
            await asyncio.sleep(delay)
            cm.stop()
            return (await asyncio.wait_for(task, timeout=25)).exit_reason

    assert asyncio.run(main()) == "signal"


# ── F10: StopIteration from decide() names the controller ──────────────────


def test_stop_iteration_in_decide_is_reported_as_an_error(caplog) -> None:
    class Once(CampaignController):
        def __init__(self, **kw) -> None:
            super().__init__(**kw)
            self.n = 0

        def decide(self, obs):
            self.n += 1
            if self.n == 2:
                return next(iter([]))  # a bare next() on an empty iterator
            return super().decide(obs)

    spec = CampaignSpec(
        name="si",
        budget=CampaignBudget(1, 1, spending={"cpu_hours": 1.0}),
        controller=Once(launch=["w"], goal_type="w", goal_n=4),
        workflows=[_type("w")],
        policy_interval_s=0.05,
        idle_exit_s=0.5,
        shutdown_timeout_s=2.0,
        decide_timeout_s=2.0,
    )
    with caplog.at_level(logging.WARNING, logger="aucam.campaign"):
        out = _run(spec)
    assert out.completed.get("w", 0) >= 4  # one cycle lost, the campaign goes on
    text = caplog.text
    assert "StopIteration" in text
    assert "interacts badly with generators" not in text, "the plumbing's error, not the cause"


# ── F4: a negative score in scientific notation ────────────────────────────


@pytest.mark.parametrize("text", ["-1.2e+02", "-1.2E-3", "-1.2", "-12", "0.8"])
def test_the_cli_reads_a_negative_score_in_any_notation(text) -> None:
    from aucam_client.cli import _parser

    args = _parser().parse_args(["emit", "--score", text])
    assert args.score == float(text)


# ── F7: an exact figure in any dimension is exact ──────────────────────────


def test_a_report_of_only_llm_tokens_is_logged_as_exact(caplog) -> None:
    async def thinks(flow, reporter) -> None:
        await reporter.emit(score=1.0, metrics={"llm_tokens": 500})

    spec = CampaignSpec(
        name="tok",
        budget=CampaignBudget(1, 1, spending={"llm_tokens": 10_000}),
        controller=CampaignController(launch=["w"], goal_type="w", goal_n=1),
        workflows=[
            WorkflowConfig(
                name="w",
                workflow=thinks,
                spending_limit={"llm_tokens": 2_000},
                resources={"cpus": 1},
                learn=False,
            )
        ],
        policy_interval_s=0.05,
        idle_exit_s=0.5,
        shutdown_timeout_s=2.0,
    )
    with caplog.at_level(logging.INFO, logger="aucam.campaign"):
        out = _run(spec)
    assert out.completed == {"w": 1}
    done = [r.getMessage() for r in caplog.records if "wf_done" in r.getMessage()]
    assert done, "no spending line was logged"
    # It reported the figure itself, so it is not an estimate from resources x time.
    assert "method=exact" in done[-1], done[-1]
    assert "resources_x_time" not in done[-1]
