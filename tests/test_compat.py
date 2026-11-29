"""Files written by an earlier AuCaM must keep working (tests/data/compat).

- checkpoint_running.json: a checkpoint written while a campaign was running
  (1 workflow running, others queued), by AuCaM before the 2026-11 fixes.
  A restarted campaign must resume from it.
- reports_aucam_client.json: reports as aucam_client (aucam-report) writes
  them for command-line workflows, which may run an older aucam_client than
  AuCaM itself.

The files are written by tests/compat_spec.py; regenerate them only on
purpose.  When a new format is introduced, add new files beside these
instead of replacing them.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
from pathlib import Path

import pytest

from src.aucam import CampaignManager, WorkflowReport, read_checkpoint
from tests.compat_spec import DATA, NAME, Driver, spec

CHECKPOINT = DATA / "checkpoint_running.json"
REPORTS = DATA / "reports_aucam_client.json"


def test_old_checkpoint_loads() -> None:
    ckpt = read_checkpoint(CHECKPOINT)
    assert ckpt is not None and ckpt.campaign_name == NAME
    assert ckpt.active and ckpt.queue  # it was written mid-run
    assert ckpt.completed >= 2 and ckpt.spent.get("cpu_hours", 0) > 0


def test_campaign_resumes_from_an_old_checkpoint(tmp_path: Path) -> None:
    old = json.loads(CHECKPOINT.read_text())
    shutil.copy(CHECKPOINT, tmp_path / f"{NAME}.json")
    ctl = Driver(n=5)
    outcome = asyncio.run(
        asyncio.wait_for(CampaignManager().run(spec(str(tmp_path), ctl)), timeout=60)
    )
    assert outcome.exit_reason == "controller_terminate"
    # Resumed, not restarted: earlier spending and completed work still count.
    assert outcome.spent["cpu_hours"] >= old["spent"]["cpu_hours"]
    assert sum(outcome.completed.values()) >= old["completed"]
    assert ctl.completed.get("sim", 0) >= 5


redis = pytest.importorskip("redis")
fakeredis = pytest.importorskip("fakeredis")


@pytest.fixture()
def redis_endpoint():
    server = fakeredis.TcpFakeServer(("127.0.0.1", 0), server_type="redis")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address
    yield f"{host}:{port}"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("kind", ["emit", "done"])
def test_reports_written_by_aucam_client_are_read(redis_endpoint, kind) -> None:
    from src.aucam import RhapsodyRedisBackend  # noqa: PLC0415

    written = json.loads(REPORTS.read_text())[kind]
    host, port = redis_endpoint.rsplit(":", 1)
    redis.Redis(host=host, port=int(port)).set(written["wf_id"], json.dumps(written))
    report = asyncio.run(RhapsodyRedisBackend(redis_endpoint).get_report(written["wf_id"]))
    assert isinstance(report, WorkflowReport)
    assert (report.wf_id, report.score, report.metrics, report.iteration) == (
        written["wf_id"],
        written["score"],
        written["metrics"],
        written["iteration"],
    )
    assert report.emitted_at == written["emitted_at"]
    assert report.done is written.get("done", False)
    assert report.returncode == written.get("returncode")
