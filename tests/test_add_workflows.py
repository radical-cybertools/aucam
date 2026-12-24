"""The controller adds workflow types to a running campaign (PolicyResult.add_workflows)."""

from __future__ import annotations

import asyncio
import logging

import pytest

from aucam import (
    CampaignBudget,
    CampaignCheckpoint,
    CampaignController,
    CampaignSpec,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    checkpoint_path,
    read_checkpoint,
    write_checkpoint,
)
from aucam.checkpoint import QueuedRequestRecord
from tests.engine import run_campaign


async def quick(flow, reporter) -> None:
    @flow.function_task
    async def step() -> float:
        return 1.0

    await reporter.emit(score=await step())


async def slow(flow) -> None:
    await asyncio.sleep(30)


def _wf(name: str, block=quick, **kw) -> WorkflowConfig:
    return WorkflowConfig(
        name=name, workflow=block, spending_limit={"cpu_hours": 1.0}, resources={"cpus": 1}, **kw
    )


class Script(CampaignController):
    """Returns the scripted PolicyResult of each cycle, then empty ones."""

    def __init__(self, *cycles: PolicyResult) -> None:
        super().__init__()
        self.cycles = list(cycles)

    def decide(self, obs: dict) -> PolicyResult:
        return self.cycles.pop(0) if self.cycles else PolicyResult()


def _spec(ctl, *workflows, **kw) -> CampaignSpec:
    return CampaignSpec(
        name="add",
        budget=CampaignBudget(
            capacity={"cpus": 8}, max_concurrent_workflows=4, max_concurrency_per_workflow=4
        ),
        controller=ctl,
        workflows=list(workflows),
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
        idle_exit_s=0.5,
        **kw,
    )


def _run(spec):
    return asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30.0))


def test_a_type_can_be_added_and_launched_in_one_cycle() -> None:
    later = _wf("later", launch_on_start=False)
    ctl = Script(
        PolicyResult(),
        PolicyResult(add_workflows=[later], launch_requests=[LaunchRequest.make("later")]),
    )
    spec = _spec(ctl, _wf("first"))
    out = _run(spec)
    assert out.completed == {"first": 1, "later": 1}
    assert [w.name for w in spec.workflows] == ["first"]  # the caller's spec is untouched


def test_a_campaign_can_start_with_no_workflows() -> None:
    # launch_on_start (the default) gives an added type its first request.
    assert _run(_spec(Script(PolicyResult(add_workflows=[_wf("w")])))).completed == {"w": 1}


def test_returning_the_same_type_every_cycle_adds_it_once(caplog) -> None:
    wfc = _wf("w")

    class Always(CampaignController):
        def decide(self, obs: dict) -> PolicyResult:
            return PolicyResult(add_workflows=[wfc], terminate=self.completed.get("w", 0) >= 1)

    with caplog.at_level(logging.WARNING, logger="aucam"):
        out = _run(_spec(Always()))
    assert out.completed == {"w": 1}
    assert "already in the campaign" not in caplog.text


def test_a_changed_type_under_a_known_name_is_refused_once(caplog) -> None:
    changed = [PolicyResult(add_workflows=[_wf("w", slow)]) for _ in range(3)]
    with caplog.at_level(logging.WARNING, logger="aucam"):
        out = _run(_spec(Script(*changed), _wf("w")))
    assert out.completed == {"w": 1}
    assert caplog.text.count("stays as it is") == 1


def test_an_added_type_is_checked_against_the_engines_backends(caplog) -> None:
    bad = [PolicyResult(add_workflows=[_wf("md", backends=["dragon"])]) for _ in range(3)]
    with caplog.at_level(logging.ERROR, logger="aucam"):
        out = _run(_spec(Script(*bad), _wf("w")))
    assert out.exit_reason == "campaign_idle"  # the campaign goes on without it
    assert out.completed == {"w": 1}
    assert "Unknown backend 'dragon'" in out.failure_examples["md"]
    assert caplog.text.count("not added") == 1


def test_a_refused_type_can_be_corrected_under_the_same_name() -> None:
    bad = PolicyResult(add_workflows=[_wf("md", backends=["dragon"])])
    good = PolicyResult(add_workflows=[_wf("md", backends=["concurrent"])])
    out = _run(_spec(Script(bad, good), _wf("w")))
    assert out.completed == {"w": 1, "md": 1}
    assert "md" not in out.failure_examples


def test_something_else_than_a_workflow_config_is_refused() -> None:
    out = _run(_spec(Script(PolicyResult(add_workflows=["sim"])), _wf("w")))
    assert out.completed == {"w": 1}
    assert "WorkflowConfig" in out.failure_examples["'sim'"]


def test_max_running_of_an_added_type_holds() -> None:
    running = {"now": 0, "max": 0}

    async def counted(flow) -> None:
        running["now"] += 1
        running["max"] = max(running["max"], running["now"])
        await asyncio.sleep(0.1)
        running["now"] -= 1

    wfc = _wf("c", counted, max_running=1, launch_on_start=False)
    reqs = [LaunchRequest.make("c") for _ in range(3)]
    out = _run(_spec(Script(PolicyResult(add_workflows=[wfc], launch_requests=reqs))))
    assert out.completed == {"c": 3} and running["max"] == 1


# ── restart ─────────────────────────────────────────────────────────────────


def test_a_running_campaigns_checkpoint_names_the_added_types(tmp_path) -> None:
    seen: list = []

    class Peek(Script):
        def decide(self, obs: dict) -> PolicyResult:
            ckpt = read_checkpoint(checkpoint_path(str(tmp_path), "add"))
            if ckpt is not None and ckpt.added_workflows:
                seen.append(ckpt.added_workflows)
            res = super().decide(obs)
            res.terminate = bool(seen)
            return res

    _run(_spec(Peek(PolicyResult(add_workflows=[_wf("s", slow)])), checkpoint_dir=str(tmp_path)))
    assert seen == [["s"]]


@pytest.mark.parametrize("added_again", [True, False])
def test_restored_requests_wait_for_the_type_to_be_added_again(tmp_path, added_again) -> None:
    contexts: list = []

    async def records(flow, context) -> None:
        contexts.append(context["seed"])

    write_checkpoint(
        checkpoint_path(str(tmp_path), "add"),
        CampaignCheckpoint(
            campaign_name="add",
            added_workflows=["later"],
            queue=[QueuedRequestRecord("later", "NORMAL", 0.0, {"seed": 7}, "test")],
        ),
    )
    # launch_on_start does not add a request on top of the restored one.
    cycles = [PolicyResult(add_workflows=[_wf("later", records)])] if added_again else []
    out = _run(_spec(Script(*cycles), checkpoint_dir=str(tmp_path)))
    assert contexts == ([7] if added_again else [])
    assert out.exit_reason == "campaign_idle"  # waiting requests do not keep it alive
