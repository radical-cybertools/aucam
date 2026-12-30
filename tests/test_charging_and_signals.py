"""What telemetry may decide about a workflow type, and signals that cross."""

from __future__ import annotations

import asyncio
import threading

import pytest

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    LaunchRequest,
    WorkflowConfig,
)
from tests.engine import run_campaign


def _campaign(controller, *workflows: WorkflowConfig, telemetry: bool = True):
    spec = CampaignSpec(
        name="c",
        budget=CampaignBudget(2, 1, spending={"cpu_hours": 10.0}),
        controller=controller,
        workflows=list(workflows),
        policy_interval_s=0.05,
        idle_exit_s=0.5,
        shutdown_timeout_s=5.0,
    )
    run = run_campaign(spec, enable_telemetry=telemetry)
    return asyncio.run(asyncio.wait_for(run, 45))


async def _good(flow, reporter) -> None:
    await asyncio.sleep(0.05)
    await reporter.emit(score=1.0, metrics={"cpu_hours": 0.001})


def _type(name: str, workflow, **kw) -> WorkflowConfig:
    return WorkflowConfig(name=name, workflow=workflow, **kw)


# ── A node's CPU percentage is not a charge ──────────────────────────────────


@pytest.mark.parametrize("telemetry", [True, False])
def test_a_type_that_cannot_be_charged_is_set_aside_with_telemetry_too(telemetry) -> None:
    async def silent(flow) -> None:
        await asyncio.sleep(2.5)  # the node is sampled every second

    out = _campaign(
        CampaignController(),
        _type("silent", silent, spending_limit={"cpu_hours": 1.0}),
        _type("good", _good, spending_limit={"cpu_hours": 1.0}, resources={"cpus": 1}),
        telemetry=telemetry,
    )
    assert out.completed == {"silent": 1, "good": 1}
    assert "cannot charge it" in out.quarantined["silent"]
    assert out.uncharged == {"silent": ["cpu_hours"]}
    assert out.spent["cpu_hours"] == pytest.approx(0.001)


# ── A type whose tasks started is not broken ─────────────────────────────────


class _AskFour(CampaignController):
    asked = 0

    def decide(self, obs):
        result = super().decide(obs)
        if self.asked < 4 and not obs["running"].get("sim") and not obs["queue_snapshot"].by_type:
            self.asked += 1
            result.launch_requests.append(LaunchRequest.make("sim"))
        return result


def _sim(workflow) -> WorkflowConfig:
    return _type(
        "sim",
        workflow,
        spending_limit={"cpu_hours": 1.0},
        resources={"cpus": 1},
        launch_on_start=False,
    )


_GOOD = {"spending_limit": {"cpu_hours": 1.0}, "resources": {"cpus": 1}}


def test_a_type_whose_tasks_start_is_not_set_aside() -> None:
    async def diverges(flow) -> None:
        @flow.function_task
        async def step():
            await asyncio.sleep(0.05)
            raise ValueError("diverged")

        await step()

    out = _campaign(_AskFour(), _sim(diverges), _type("good", _good, **_GOOD))
    assert out.quarantined == {}
    assert out.failed == {"sim": 4}


def test_a_type_that_starts_no_task_is_still_set_aside() -> None:
    async def broken(flow) -> None:
        raise ImportError("no module named 'sim'")

    out = _campaign(_AskFour(), _sim(broken), _type("good", _good, **_GOOD))
    assert "without producing anything" in out.quarantined["sim"]
    assert out.failed == {"sim": 2}


# ── A signal sent while the program reads the one before it ──────────────────


def test_a_signal_sent_while_another_is_read_is_not_lost() -> None:
    """Every signal written is read, or replaced by a later one: the last is never lost."""
    fakeredis = pytest.importorskip("fakeredis")
    import redis

    from aucam_client import Reporter

    server = fakeredis.TcpFakeServer(("127.0.0.1", 0), server_type="redis")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address
    try:
        writer = redis.Redis(host=host, port=port, protocol=2)
        rep = Reporter(wf_id="w", endpoint=f"{host}:{port}", backend="redis")
        client = rep._redis()
        writer.set("w:signal", "CANCEL")

        # A second CANCEL arrives right after the first command has been answered.
        sent = []

        def after(real):
            def call(*args, **kw):
                answer = real(*args, **kw)
                if not sent:
                    sent.append(writer.set("w:signal", "CANCEL"))
                return answer

            return call

        client.execute_command = after(client.execute_command)
        pipeline = client.pipeline

        def patched(*args, **kw):
            pipe = pipeline(*args, **kw)
            pipe.execute = after(pipe.execute)
            return pipe

        client.pipeline = patched

        assert rep.poll_signal() == "CANCEL"
        assert sent
        assert rep.poll_signal() == "CANCEL"  # the one written during the read is not lost
        assert rep.poll_signal() is None
    finally:
        server.shutdown()
        server.server_close()
