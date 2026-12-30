"""Language-neutral reporting for command-line workflows (aucam_client).

Uses a fakeredis TCP server, so both CM (RhapsodyRedisBackend) and a
command-line workflow in its own process talk to the same "Redis".
"""

from __future__ import annotations

import asyncio
import json
import pickle
import subprocess
import sys
import threading

import pytest

redis = pytest.importorskip("redis")
fakeredis = pytest.importorskip("fakeredis")

from aucam import (  # noqa: E402
    CampaignBudget,
    CampaignController,
    CampaignDecision,
    CampaignSpec,
    LaunchPriority,
    LaunchRequest,
    PolicyResult,
    RhapsodyRedisBackend,
    WorkflowConfig,
)
from aucam_client import Reporter, ReporterConfigError, encode_report  # noqa: E402
from aucam_client.cli import main as cli_main  # noqa: E402
from tests.engine import program, run_campaign  # noqa: E402


@pytest.fixture()
def redis_endpoint():
    server = fakeredis.TcpFakeServer(("127.0.0.1", 0), server_type="redis")
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    host, port = server.server_address
    yield f"{host}:{port}"
    server.shutdown()
    server.server_close()


@pytest.fixture()
def cm_env(monkeypatch, redis_endpoint):
    monkeypatch.setenv("CM_WORKFLOW_ID", "camp.wf.1")
    monkeypatch.setenv("CM_DATA_ENDPOINT", redis_endpoint)
    monkeypatch.setenv("CM_DATA_BACKEND", "redis")
    return redis_endpoint


def test_report_is_json_and_read_by_backend(cm_env) -> None:
    Reporter().emit(score={"energy": -8.5}, metrics={"cpu_hours": 0.2}, iteration=3)
    host, port = cm_env.rsplit(":", 1)
    raw = redis.Redis(host=host, port=int(port)).get("camp.wf.1")
    assert json.loads(raw)["score"] == {"energy": -8.5}  # plain JSON on the wire
    report = asyncio.run(RhapsodyRedisBackend(cm_env).get_report("camp.wf.1"))
    assert report.score == {"energy": -8.5}
    assert report.metrics == {"cpu_hours": 0.2} and report.iteration == 3


def test_done_report_keeps_the_last_metrics(cm_env) -> None:
    rep = Reporter()
    rep.emit(score=0.7, metrics={"cpu_hours": 0.3}, iteration=5)
    rep.done(3)
    report = asyncio.run(RhapsodyRedisBackend(cm_env).get_report("camp.wf.1"))
    assert report.done is True and report.returncode == 3
    assert report.score == 0.7 and report.metrics == {"cpu_hours": 0.3}
    assert cli_main(["done", "--rc", "0"]) == 0
    report = asyncio.run(RhapsodyRedisBackend(cm_env).get_report("camp.wf.1"))
    assert report.done is True and report.returncode == 0


_UNPICKLED: list[str] = []


def _record_unpickle(tag: str) -> str:
    """Runs only if someone unpickles a _PickleBomb."""
    _UNPICKLED.append(tag)
    return tag


class _PickleBomb:
    """Unpickling it calls _record_unpickle: stands in for arbitrary code."""

    def __reduce__(self):
        return (_record_unpickle, ("ran",))


def _redis(endpoint: str):
    host, port = endpoint.rsplit(":", 1)
    return redis.Redis(host=host, port=int(port))


def test_backend_never_unpickles_reports(cm_env, caplog) -> None:
    _UNPICKLED.clear()
    payload = {"wf_id": "w", "score": _PickleBomb(), "metrics": {}, "emitted_at": 1.0}
    _redis(cm_env).set("w", pickle.dumps(payload))
    with caplog.at_level("WARNING", logger="aucam.data_backend"):
        report = asyncio.run(RhapsodyRedisBackend(cm_env).get_report("w"))
    assert report is None
    assert _UNPICKLED == []  # the payload's code did not run
    assert "pickled" in caplog.text


@pytest.mark.parametrize("raw", [b"\xff\xfe not utf-8", b"{not json", b"[1, 2]", b'"text"'])
def test_backend_ignores_reports_that_are_not_a_json_object(cm_env, raw) -> None:
    _redis(cm_env).set("w", raw)
    assert asyncio.run(RhapsodyRedisBackend(cm_env).get_report("w")) is None


def test_backend_cleans_malformed_json_reports(cm_env) -> None:
    raw = {
        "wf_id": "w",
        "score": 1.0,
        "metrics": {"cpu_seconds": "n/a", "node_id": 7, "x": "kept"},
        "emitted_at": "soon",
        "iteration": "2",
        "added_by_a_newer_client": True,
    }
    _redis(cm_env).set("w", json.dumps(raw))
    report = asyncio.run(RhapsodyRedisBackend(cm_env).get_report("w"))
    assert report.score == 1.0 and report.iteration == 2
    assert report.metrics == {"node_id": "7", "x": "kept"}
    assert isinstance(report.emitted_at, float)


def test_python_reporter_writes_json(cm_env) -> None:
    backend = RhapsodyRedisBackend(cm_env)
    reporter = backend.make_reporter("camp.py.1")
    asyncio.run(reporter.emit(score={"loss": 0.25}, metrics={"cpu_hours": 0.5}, iteration=4))
    raw = _redis(cm_env).get("camp.py.1")
    assert json.loads(raw.decode("utf-8"))["score"] == {"loss": 0.25}  # JSON, not pickle
    report = asyncio.run(backend.get_report("camp.py.1"))
    assert report.score == {"loss": 0.25}
    assert report.metrics == {"cpu_hours": 0.5} and report.iteration == 4


def test_redis_backend_signals_and_cleanup(cm_env) -> None:
    async def go() -> None:
        backend = RhapsodyRedisBackend(cm_env)
        reporter = backend.make_reporter("camp.py.4")
        assert await backend.poll_signal("camp.py.4") is None
        await backend.write_signal("camp.py.4", CampaignDecision.PAUSE)
        assert await backend.poll_signal("camp.py.4") == CampaignDecision.PAUSE  # peek
        assert await reporter.poll() == CampaignDecision.PAUSE  # consumed
        assert await reporter.poll() is None
        await backend.write_signal("camp.py.4", CampaignDecision.CANCEL)
        await backend.clear_signal("camp.py.4")
        assert await backend.poll_signal("camp.py.4") is None
        await reporter.emit(score=1.0)
        await backend.write_signal("camp.py.4", CampaignDecision.RESUME)
        await backend.delete_report("camp.py.4")  # report and signal both gone
        assert await backend.get_report("camp.py.4") is None
        assert await backend.poll_signal("camp.py.4") is None

    asyncio.run(go())


class _Scalar:
    """Duck-types a NumPy scalar (``.item()``)."""

    def item(self) -> float:
        return 0.5


class _Array:
    """Duck-types a NumPy array (``.tolist()``)."""

    def tolist(self) -> list:
        return [1.0, 2.0]


def test_python_reporter_converts_numpy_like_values(cm_env) -> None:
    backend = RhapsodyRedisBackend(cm_env)
    reporter = backend.make_reporter("camp.py.2")
    asyncio.run(reporter.emit(score=_Scalar(), metrics={"curve": _Array()}))
    report = asyncio.run(backend.get_report("camp.py.2"))
    assert report.score == 0.5 and report.metrics == {"curve": [1.0, 2.0]}


def test_python_reporter_rejects_non_json_values(cm_env) -> None:
    reporter = RhapsodyRedisBackend(cm_env).make_reporter("camp.py.3")
    with pytest.raises(TypeError, match="JSON-serializable"):
        asyncio.run(reporter.emit(score=object()))
    assert _redis(cm_env).get("camp.py.3") is None  # nothing written


def test_signals(cm_env) -> None:
    backend = RhapsodyRedisBackend(cm_env)
    rep = Reporter()
    assert rep.poll_signal() is None
    asyncio.run(backend.write_signal("camp.wf.1", CampaignDecision.PAUSE))
    assert rep.poll_signal() == "PAUSE"
    assert rep.poll_signal() is None  # consumed
    asyncio.run(backend.write_signal("camp.wf.1", CampaignDecision.CANCEL))
    assert rep.poll_signal() == "CANCEL"


def test_cancel_signal_ends_wait_and_cli(cm_env, capsys) -> None:
    backend = RhapsodyRedisBackend(cm_env)
    rep = Reporter()
    asyncio.run(backend.write_signal("camp.wf.1", CampaignDecision.CANCEL))
    assert rep.wait_for_resume(interval=0.01) == "CANCEL"  # a paused program gets CANCEL
    asyncio.run(backend.write_signal("camp.wf.1", CampaignDecision.CANCEL))
    assert cli_main(["signal"]) == 0
    assert capsys.readouterr().out.strip() == "CANCEL"
    asyncio.run(backend.write_signal("camp.wf.1", CampaignDecision.RESUME))
    assert cli_main(["wait-resume", "--interval", "0.01"]) == 0
    assert capsys.readouterr().out.strip() == "RESUME"


def test_non_json_score_rejected() -> None:
    with pytest.raises(TypeError, match="JSON-serializable"):
        encode_report("w", score=object())


def test_missing_environment(monkeypatch) -> None:
    for k in ("CM_WORKFLOW_ID", "CM_DATA_ENDPOINT", "CM_DATA_BACKEND"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(ReporterConfigError):
        Reporter()
    assert cli_main(["signal"]) == 2


def test_cli_emit_and_signal(cm_env, capsys) -> None:
    assert (
        cli_main(
            [
                "emit",
                "--score",
                "0.75",
                "--metric",
                "cpu_hours=1.5",
                "--metric",
                "stage=fold",
                "--iteration",
                "2",
            ]
        )
        == 0
    )
    report = asyncio.run(RhapsodyRedisBackend(cm_env).get_report("camp.wf.1"))
    assert report.score == 0.75
    assert report.metrics == {"cpu_hours": 1.5, "stage": "fold"}
    asyncio.run(RhapsodyRedisBackend(cm_env).write_signal("camp.wf.1", CampaignDecision.RESUME))
    assert cli_main(["signal"]) == 0
    assert capsys.readouterr().out.strip() == "RESUME"


# ── end to end: a bash workflow reports through the command-line tool ──────────


class Collect(CampaignController):
    def __init__(self) -> None:
        super().__init__()
        self.results: list = []
        self._sent = False

    def on_complete(self, result) -> None:
        super().on_complete(result)
        self.results.append(result)

    def decide(self, obs) -> PolicyResult:
        reqs = []
        if not self._sent:
            self._sent = True
            reqs = [LaunchRequest.make("sh", LaunchPriority.NORMAL)]
        return PolicyResult(launch_requests=reqs, terminate=bool(self.results))


def test_shell_workflow_reports_through_cli(redis_endpoint) -> None:
    script = (
        f"{sys.executable} -m aucam_client emit --score 0.9 --metric cpu_hours=0.01 --iteration 1"
    )
    ctl = Collect()
    spec = CampaignSpec(
        name="shellcamp",
        budget=CampaignBudget(max_concurrent_workflows=1, max_concurrency_per_workflow=1),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="sh",
                launch_on_start=False,
                workflow=program("bash", "-c", script),
            )
        ],
        data_backend=RhapsodyRedisBackend(redis_endpoint),
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60.0))
    r = ctl.results[0]
    assert r.returncode == 0
    assert r.final_score == 0.9
    assert r.final_metrics == {"cpu_hours": 0.01}


def test_python_workflow_reports_through_redis(redis_endpoint) -> None:
    async def py_wf(flow, reporter) -> None:
        await reporter.emit(score=0.4, metrics={"cpu_hours": 0.01}, iteration=1)
        await reporter.emit(score=0.8, metrics={"cpu_hours": 0.02}, iteration=2)

    class CollectPy(Collect):
        def decide(self, obs) -> PolicyResult:
            reqs = []
            if not self._sent:
                self._sent = True
                reqs = [LaunchRequest.make("py", LaunchPriority.NORMAL)]
            return PolicyResult(launch_requests=reqs, terminate=bool(self.results))

    ctl = CollectPy()
    spec = CampaignSpec(
        name="pycamp",
        budget=CampaignBudget(max_concurrent_workflows=1, max_concurrency_per_workflow=1),
        controller=ctl,
        workflows=[
            WorkflowConfig(
                spending_limit={"cpu_hours": 1000.0},
                resources={"cpus": 1},
                name="py",
                launch_on_start=False,
                workflow=py_wf,
            )
        ],
        data_backend=RhapsodyRedisBackend(redis_endpoint),
        policy_interval_s=0.05,
        shutdown_timeout_s=5.0,
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=60.0))
    r = ctl.results[0]
    assert r.returncode == 0
    assert r.final_score == 0.8  # the last report, read back as JSON
    assert r.final_metrics == {"cpu_hours": 0.02}


def test_python_module_entry_point(cm_env) -> None:
    out = subprocess.run(
        [sys.executable, "-m", "aucam_client", "signal"], capture_output=True, text=True
    )
    assert out.returncode == 0 and out.stdout == ""


def test_backend_reuses_one_redis_client(cm_env, monkeypatch) -> None:
    made = []
    real = redis.Redis

    def counting(*a, **kw):
        made.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(redis, "Redis", counting)
    backend = RhapsodyRedisBackend(cm_env)
    reporter = backend.make_reporter("camp.py.9")

    async def go() -> None:
        for i in range(5):
            await reporter.emit(score=float(i))
            await backend.get_report("camp.py.9")
            await backend.write_signal("camp.py.9", CampaignDecision.PAUSE)
            await reporter.poll()
        await backend.delete_report("camp.py.9")

    asyncio.run(go())
    assert len(made) == 1  # one client for the backend and its reporters (D1)
    backend.close()
    asyncio.run(backend.poll_signal("camp.py.9"))  # reconnects after close
    assert len(made) == 2


@pytest.mark.parametrize(
    ("descriptor", "host", "port", "endpoint"),
    [
        ("localhost:6379", "localhost", 6379, "localhost:6379"),
        ("10.0.0.5:7000", "10.0.0.5", 7000, "10.0.0.5:7000"),
        ("[::1]:6379", "::1", 6379, "[::1]:6379"),
        ("fe80::1:6380", "fe80::1", 6380, "[fe80::1]:6380"),
    ],
)
def test_backend_endpoint_parsing(descriptor, host, port, endpoint) -> None:
    backend = RhapsodyRedisBackend(descriptor)
    assert (backend._host, backend._port, backend.endpoint()) == (host, port, endpoint)


@pytest.mark.parametrize("descriptor", ["localhost", "host:port", ":6379", ""])
def test_backend_rejects_bad_endpoints(descriptor) -> None:
    with pytest.raises(ValueError, match="host:port"):
        RhapsodyRedisBackend(descriptor)


@pytest.mark.parametrize("text", ['["ab"]', '[["a", 1]]', "[]", "5", '"a"'])
def test_metrics_must_be_a_json_object(cm_env, capsys, text) -> None:
    assert cli_main(["emit", "--metrics", text]) == 2
    assert "--metrics must be a JSON object" in capsys.readouterr().err
