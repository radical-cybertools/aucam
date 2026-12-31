"""One contract, every data backend.

The rest of the suite runs on ``LocalDictBackend``, so anything the HPC
backends do differently is invisible to it -- which is how a cancel came to be
erased on Redis and Dragon by a sequence no test could reach (S1, the fifth
scan).  These tests put the same sequences to every backend and compare the
answers, so a divergence fails here instead of surfacing on a cluster.

``RhapsodyRedisBackend`` needs a ``redis-server`` on PATH and
``AUCAM_REDIS_TESTS=1``, the repository's opt-in for Redis.  The Dragon
backend's ``radex`` client is faked: the point is AuCaM's own logic -- the
keys, the sentinels and what each call leaves behind -- not Dragon's transport.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import subprocess
import sys
import time
import types

import pytest

from aucam import CampaignDecision, LocalDictBackend, RadexDragonBackend, RhapsodyRedisBackend

WF = "c.sim.1"


# ── the fake Dragon client ───────────────────────────────────────────────────


class _FakeDragonClient:
    """A DDict as radex presents one: picklable values, and `contains`."""

    stores: dict[str, dict] = {}

    def __init__(self, descriptor: str, timeout: int = 0) -> None:
        self._d = self.stores.setdefault(descriptor, {})

    def put_picklable(self, key: str, value: object) -> None:
        self._d[key] = value

    def get_picklable(self, key: str) -> object:
        return self._d[key]

    def contains(self, key: str) -> bool:
        return key in self._d


@pytest.fixture
def fake_radex(monkeypatch):
    core = types.ModuleType("radex.clients.core")
    core.DragonClient = _FakeDragonClient
    clients = types.ModuleType("radex.clients")
    clients.core = core
    radex = types.ModuleType("radex")
    radex.clients = clients
    for name, mod in (
        ("radex", radex),
        ("radex.clients", clients),
        ("radex.clients.core", core),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    _FakeDragonClient.stores.clear()
    yield
    _FakeDragonClient.stores.clear()


# ── a redis-server of our own ────────────────────────────────────────────────


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def redis_descriptor():
    server = shutil.which("redis-server")
    if server is None or os.environ.get("AUCAM_REDIS_TESTS") != "1":
        pytest.skip("needs redis-server on PATH and AUCAM_REDIS_TESTS=1")
    port = _free_port()
    proc = subprocess.Popen(
        [server, "--port", str(port), "--save", "", "--appendonly", "no"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 20
        while time.time() < deadline:
            with socket.socket() as s:
                s.settimeout(0.2)
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            if proc.poll() is not None:
                pytest.skip("redis-server exited at startup")
            time.sleep(0.05)
        else:
            pytest.skip("redis-server did not start in time")
        yield f"127.0.0.1:{port}"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.fixture(params=["local", "dragon", "redis"])
def backend(request):
    """Each backend in turn, set up and torn down the way a campaign would."""
    kind = request.param
    if kind == "local":
        yield LocalDictBackend()
        return
    if kind == "dragon":
        request.getfixturevalue("fake_radex")
        made = RadexDragonBackend("fake-ddict:1")
        try:
            yield made
        finally:
            made.close()
        return
    made = RhapsodyRedisBackend(request.getfixturevalue("redis_descriptor"))
    try:
        yield made
    finally:
        made.close()


def _run(coro):
    return asyncio.run(coro)


# ── the signal channel: AuCaM writes, the workflow reads ─────────────────────


def test_a_signal_that_was_written_is_read_back(backend) -> None:
    async def go():
        await backend.write_signal(WF, CampaignDecision.CANCEL)
        return await backend.poll_signal(WF)

    assert _run(go()) is CampaignDecision.CANCEL


def test_no_signal_reads_as_none(backend) -> None:
    assert _run(backend.poll_signal("never.written.1")) is None


def test_aucams_own_poll_does_not_consume_the_signal(backend) -> None:
    # poll_signal is AuCaM looking at what it wrote; only the workflow's
    # reporter.poll() takes it.  A consuming poll_signal would make AuCaM lose
    # its own signal by looking at it.
    async def go():
        await backend.write_signal(WF, CampaignDecision.PAUSE)
        first = await backend.poll_signal(WF)
        second = await backend.poll_signal(WF)
        return first, second

    assert _run(go()) == (CampaignDecision.PAUSE, CampaignDecision.PAUSE)


def test_a_signal_is_overwritten_not_queued(backend) -> None:
    async def go():
        await backend.write_signal(WF, CampaignDecision.PAUSE)
        await backend.write_signal(WF, CampaignDecision.CANCEL)
        return await backend.poll_signal(WF)

    assert _run(go()) is CampaignDecision.CANCEL


def test_clearing_a_signal_leaves_nothing_to_read(backend) -> None:
    async def go():
        await backend.write_signal(WF, CampaignDecision.CANCEL)
        await backend.clear_signal(WF)
        return await backend.poll_signal(WF)

    assert _run(go()) is None


def test_clearing_a_signal_that_is_not_there_is_not_an_error(backend) -> None:
    async def go():
        await backend.clear_signal("never.written.1")
        await backend.write_signal(WF, CampaignDecision.CANCEL)
        await backend.clear_signal(WF)
        await backend.clear_signal(WF)
        return await backend.poll_signal(WF)

    assert _run(go()) is None


def test_a_signal_can_be_written_again_after_it_was_cleared(backend) -> None:
    # What _retire_report does for an adopted program: clear the stale signal,
    # then write the CANCEL that has to outlive it.  A backend that marked the
    # key consumed in a way a later write could not replace would lose it.
    async def go():
        await backend.write_signal(WF, CampaignDecision.PAUSE)
        await backend.clear_signal(WF)
        await backend.write_signal(WF, CampaignDecision.CANCEL)
        return await backend.poll_signal(WF)

    assert _run(go()) is CampaignDecision.CANCEL


# ── the report channel: the workflow writes, AuCaM reads ─────────────────────


def test_a_report_the_workflow_emitted_is_read_back(backend) -> None:
    async def go():
        reporter = backend.make_reporter(WF)
        await reporter.emit(score=-9.5, metrics={"rmse": 0.25}, iteration=3)
        return await backend.get_report(WF)

    report = _run(go())
    assert report is not None
    assert (report.wf_id, report.score, report.iteration) == (WF, -9.5, 3)
    assert report.metrics == {"rmse": 0.25}
    assert report.emitted_at > 0


def test_no_report_reads_as_none(backend) -> None:
    assert _run(backend.get_report("never.reported.1")) is None


def test_a_later_report_replaces_the_one_before(backend) -> None:
    async def go():
        reporter = backend.make_reporter(WF)
        await reporter.emit(score=1.0, iteration=1)
        await reporter.emit(score=2.0, iteration=2)
        return await backend.get_report(WF)

    report = _run(go())
    assert (report.score, report.iteration) == (2.0, 2)


def test_deleting_a_report_leaves_nothing_to_read(backend) -> None:
    async def go():
        reporter = backend.make_reporter(WF)
        await reporter.emit(score=1.0)
        await backend.delete_report(WF)
        return await backend.get_report(WF)

    assert _run(go()) is None


def test_deleting_a_report_that_is_not_there_is_not_an_error(backend) -> None:
    async def go():
        await backend.delete_report("never.reported.1")
        return await backend.get_report("never.reported.1")

    assert _run(go()) is None


def test_retiring_a_workflow_leaves_no_signal_behind(backend) -> None:
    # delete_report retires the workflow, signal included.  The HPC backends
    # always did; LocalDictBackend used to keep the signal, which left AuCaM's
    # tests unable to see a sequence that depended on either behaviour.
    async def go():
        await backend.write_signal(WF, CampaignDecision.CANCEL)
        await backend.delete_report(WF)
        return await backend.poll_signal(WF)

    assert _run(go()) is None


# ── what the workflow's reporter does ────────────────────────────────────────


def test_the_workflows_poll_takes_the_signal(backend) -> None:
    # The workflow acts on a decision once.  A second poll must not hand it
    # the same CANCEL again after it has already begun stopping.
    async def go():
        reporter = backend.make_reporter(WF)
        await backend.write_signal(WF, CampaignDecision.CANCEL)
        first = await reporter.poll()
        second = await reporter.poll()
        return first, second

    assert _run(go()) == (CampaignDecision.CANCEL, None)


def test_the_workflows_poll_with_no_signal_reads_none(backend) -> None:
    async def go():
        return await backend.make_reporter(WF).poll()

    assert _run(go()) is None


def test_the_endpoint_is_a_string_or_none(backend) -> None:
    endpoint = backend.endpoint()
    assert endpoint is None or isinstance(endpoint, str)
