"""What the third scan left after #123 and #124."""

from __future__ import annotations

import asyncio
import logging

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    LaunchPriority,
    SchedulingPolicy,
    WorkflowConfig,
)
from aucam.types import LaunchRequest

from .engine import run_campaign


def _request(wf_type: str) -> LaunchRequest:
    return LaunchRequest(wf_type, LaunchPriority.NORMAL, 0.0, "c", {}, "test")


def _type(workflow, **kw) -> WorkflowConfig:
    kw = {"spending_limit": {"cpu_hours": 1.0}, "resources": {"cpus": 1}, **kw}
    return WorkflowConfig(workflow=workflow, **kw)


def _spec(controller, workflows, **kw) -> CampaignSpec:
    kw = {
        "policy_interval_s": 0.05,
        "idle_exit_s": 0.3,
        "shutdown_timeout_s": 2.0,
        **kw,
    }
    return CampaignSpec(
        name="c",
        budget=CampaignBudget(2, 2, spending={"cpu_hours": kw.pop("budget", 10.0)}),
        controller=controller,
        workflows=workflows,
        **kw,
    )


async def cheap(flow, reporter) -> None:
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.05})


# ── B34: what select() is allowed to return ──────────────────────────────────


class Invents(SchedulingPolicy):
    """Adds a request of its own, of a type the campaign never registered."""

    def select(self, candidates, ctx):
        return [*candidates, _request("nowhere")]


def test_a_request_the_policy_invented_does_not_end_the_campaign() -> None:
    spec = _spec(
        CampaignController(launch=["w"], goal_type="w", goal_n=2),
        [_type(cheap, name="w")],
        scheduling_policy=Invents(),
    )
    outcome = asyncio.run(asyncio.wait_for(run_campaign(spec), 20))
    # The invented pick is left out; the real candidates beside it go ahead.
    assert outcome.exit_reason == "goals_satisfied"
    assert outcome.completed.get("w", 0) >= 2
    assert "nowhere" not in outcome.completed


# ── B35: a workflow killed, not one that stopped itself ──────────────────────


def test_a_workflow_killed_mid_grace_reports_a_forced_cancel() -> None:
    seen: list[tuple[int, str | None]] = []

    class Watch(CampaignController):
        def on_complete(self, result) -> None:
            seen.append((result.returncode, result.cancel))

    async def stubborn(flow, reporter) -> None:
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.01})
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            await asyncio.sleep(0.5)  # still going when it is killed
            raise

    spec = _spec(
        Watch(launch=["w"]),
        [_type(stubborn, name="w", cancel_grace_s=20.0)],  # longer than the shutdown
        shutdown_timeout_s=0.5,
    )

    async def main() -> None:
        task = asyncio.ensure_future(run_campaign(spec))
        await asyncio.sleep(2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.3)

    asyncio.run(asyncio.wait_for(main(), 30))
    assert seen, "the workflow never finished"
    # It was asked to stop and then killed: not a graceful exit of its own.
    assert seen[0] == (-1, "forced")


def test_a_graceful_cancel_clears_its_signal_even_when_it_is_then_killed() -> None:
    """The CANCEL signal is the workflow's to clear, however the run ended.

    It used to be cleared only where the report still said "graceful", which is
    the same condition as "the workflow stopped by itself".
    """
    from aucam.data_backend import LocalDictBackend

    backend = LocalDictBackend()

    async def stubborn(flow, reporter) -> None:
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.01})
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            await asyncio.sleep(0.5)
            raise

    spec = _spec(
        CampaignController(launch=["w"]),
        [_type(stubborn, name="w", cancel_grace_s=20.0)],
        shutdown_timeout_s=0.5,
        data_backend=backend,
    )

    async def main() -> None:
        task = asyncio.ensure_future(run_campaign(spec))
        await asyncio.sleep(2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.5)

    asyncio.run(asyncio.wait_for(main(), 30))
    assert backend._signals == {}, "a CANCEL signal was left behind"


# ── B36: a resource profile is its own node's ────────────────────────────────


def _resource_events(wf_id: str):
    from aucam import _asyncflow

    def ev(etype, t, **kw):
        return {"event_type": etype, "event_time": t, "task_id": wf_id, **kw}

    return [
        ev(_asyncflow.TASK_STARTED, 0.0),
        ev(_asyncflow.RESOURCE_UPDATE, 1.0, cpu_percent=90.0, memory_percent=80.0, node_id="a"),
        ev(_asyncflow.RESOURCE_UPDATE, 2.0, cpu_percent=0.0, memory_percent=0.0, node_id="b"),
        ev(list(_asyncflow.TASK_END_EVENTS)[0], 3.0),
    ]


def test_a_profile_leaves_out_the_nodes_the_workflow_did_not_run_on() -> None:
    from aucam._campaign_support import _correlate_events

    own = _correlate_events("wf", 3.0, iter(_resource_events("wf")), node_id="a")
    assert own["cpu_percent_avg"] == pytest.approx(90.0)
    assert own["cpu_percent_peak"] == pytest.approx(90.0)
    assert own["nodes"] == ["a"]
    assert own["n_samples"] == 1


def test_a_profile_keeps_every_sample_when_the_node_is_not_known() -> None:
    from aucam._campaign_support import _correlate_events

    both = _correlate_events("wf", 3.0, iter(_resource_events("wf")))
    assert both["cpu_percent_avg"] == pytest.approx(45.0)
    assert both["n_samples"] == 2


def test_a_profile_keeps_samples_that_name_no_node() -> None:
    from aucam import _asyncflow
    from aucam._campaign_support import _correlate_events

    events = [
        {"event_type": _asyncflow.TASK_STARTED, "event_time": 0.0, "task_id": "wf"},
        {
            "event_type": _asyncflow.RESOURCE_UPDATE,
            "event_time": 1.0,
            "task_id": "wf",
            "cpu_percent": 70.0,
            "memory_percent": 10.0,
        },
        {
            "event_type": list(_asyncflow.TASK_END_EVENTS)[0],
            "event_time": 2.0,
            "task_id": "wf",
        },
    ]
    # Nothing says which node these came from, so the workflow's own node
    # cannot be used to pick: they are all it has.
    out = _correlate_events("wf", 2.0, iter(events), node_id="a")
    assert out["cpu_percent_avg"] == pytest.approx(70.0)


# ── B37: a floor above the type's own limit ──────────────────────────────────


def test_a_floor_above_the_types_limit_is_warned_about(caplog) -> None:
    spec = _spec(
        CampaignController(launch=["w"]),
        [
            _type(
                cheap,
                name="w",
                spending_limit={"cpu_hours": 0.5},
                budget_floor={"cpu_hours": 2.0},
            )
        ],
    )
    with caplog.at_level(logging.WARNING, logger="aucam.campaign"):
        asyncio.run(asyncio.wait_for(run_campaign(spec), 20))
    assert any("budget_floor" in r.getMessage() for r in caplog.records)


def test_requests_dropped_for_their_floor_are_warned_about_once(caplog) -> None:
    """A request below the floor is dropped each time the controller asks."""

    class Asks(CampaignController):
        n = 0

        def decide(self, obs):
            self.n += 1
            res = super().decide(obs)
            res.launch_requests = [LaunchRequest.make("w", spending_limit={"cpu_hours": 0.1})]
            res.terminate = self.n >= 5
            return res

    wf = _type(
        cheap,
        name="w",
        spending_limit={"cpu_hours": 2.0},
        budget_floor={"cpu_hours": 1.0},
        launch_on_start=False,
    )
    with caplog.at_level(logging.INFO, logger="aucam.campaign"):
        asyncio.run(asyncio.wait_for(run_campaign(_spec(Asks(), [wf])), 20))
    drops = [r.levelno for r in caplog.records if "DROP w" in r.getMessage()]
    assert len(drops) > 1
    assert drops == [logging.WARNING] + [logging.INFO] * (len(drops) - 1)


def test_a_floor_at_or_below_the_limit_is_not_warned_about(caplog) -> None:
    spec = _spec(
        CampaignController(launch=["w"], goal_type="w", goal_n=1),
        [
            _type(
                cheap,
                name="w",
                spending_limit={"cpu_hours": 0.5},
                budget_floor={"cpu_hours": 0.5},
            )
        ],
    )
    with caplog.at_level(logging.WARNING, logger="aucam.campaign"):
        asyncio.run(asyncio.wait_for(run_campaign(spec), 20))
    assert not any("budget_floor" in r.getMessage() for r in caplog.records)
