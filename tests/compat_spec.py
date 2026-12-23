"""The campaign that tests/data/compat/*.json were written from.

tests/test_compat.py loads those files, written by an earlier AuCaM, with the
current code.  Regenerate them only on purpose (python -m tests.compat_spec)
— the point is that files written by older versions keep working.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path

from aucam import (
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    Goal,
    LaunchRequest,
    PolicyResult,
    WorkflowConfig,
    WorkflowDependency,
)
from tests.engine import run_campaign

DATA = Path(__file__).parent / "data" / "compat"
NAME = "compat"
H = 3600.0


async def sim(flow, reporter, context: dict) -> None:
    for i in range(1, 4):
        await asyncio.sleep(0.05)
        await reporter.emit(score=0.2 * i, metrics={"cpu_hours": i / H}, iteration=i)


async def post(flow, reporter) -> None:
    await asyncio.sleep(0.05)
    await reporter.emit(score=1.0)


class Driver(CampaignController):
    """Queue a few sims with their own context and limits; stop after ``n``."""

    def __init__(self, n: int, snapshot_to: Path | None = None) -> None:
        super().__init__()
        self.n = n
        self.cycles = 0
        self.snapshot_to = snapshot_to
        self.taken = False

    def goals(self) -> list[Goal]:
        return [Goal("high", "score", 5.0, "maximize")]  # never met: the run ends by terminate

    def decide(self, obs: dict) -> PolicyResult:
        self.cycles += 1
        reqs = []
        if self.cycles == 1:
            reqs = [
                LaunchRequest.make("sim", context={"seed": i}, spending_limit={"cpu_hours": 10 / H})
                for i in range(6)
            ]
        done = self.completed.get("sim", 0)
        return PolicyResult(launch_requests=reqs, terminate=done >= self.n)


def spec(checkpoint_dir: str, controller: CampaignController) -> CampaignSpec:
    return CampaignSpec(
        name=NAME,
        budget=CampaignBudget(
            capacity={"cpus": 8},
            max_concurrent_workflows=1,
            max_concurrency_per_workflow=1,
            spending={"cpu_hours": 100 / H},
        ),
        controller=controller,
        workflows=[
            WorkflowConfig(
                name="sim",
                workflow=sim,
                launch_on_start=False,
                spending_limit={"cpu_hours": 10 / H},
                resources={"cpus": 2},
            ),
            WorkflowConfig(
                name="post",
                workflow=post,
                launch_on_start=False,
                spending_limit={"cpu_hours": 1 / H},
                resources={"cpus": 1},
            ),
        ],
        dependencies=[WorkflowDependency(source="sim", target="post")],
        policy_interval_s=0.02,
        shutdown_timeout_s=5.0,
        checkpoint_dir=checkpoint_dir,
    )


def _write_fixtures() -> None:
    """Run the campaign and keep a checkpoint written while it was running."""
    from aucam_client import encode_report  # noqa: PLC0415

    DATA.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    ckpt = tmp / f"{NAME}.json"
    kept = DATA / "checkpoint_running.json"

    class Snap(Driver):
        def decide(self, obs: dict) -> PolicyResult:
            # After 2 sims: 1 running, the rest queued, post held/queued.
            if not self.taken and self.completed.get("sim", 0) >= 2 and ckpt.exists():
                data = json.loads(ckpt.read_text())
                if data.get("active") and data.get("queue"):
                    shutil.copy(ckpt, kept)
                    self.taken = True
            return super().decide(obs)

    ctl = Snap(n=5)
    asyncio.run(asyncio.wait_for(run_campaign(spec(str(tmp), ctl)), timeout=60))
    assert ctl.taken, "no mid-run checkpoint was taken"
    reports = {
        "emit": encode_report(
            "compat.sim.0001",
            score={"loss": 0.25},
            metrics={"cpu_hours": 0.5},
            iteration=3,
            emitted_at=1_700_000_000.0,
        ),
        "done": encode_report(
            "compat.sim.0001",
            score=0.9,
            metrics={"cpu_hours": 0.75},
            iteration=4,
            emitted_at=1_700_000_100.0,
            done=True,
            returncode=0,
        ),
    }
    (DATA / "reports_aucam_client.json").write_text(json.dumps(reports, indent=1) + "\n")
    print(f"wrote {kept} and {DATA / 'reports_aucam_client.json'}")


if __name__ == "__main__":
    if "--write" not in sys.argv:
        sys.exit("usage: python -m tests.compat_spec --write   (only on purpose; see docstring)")
    _write_fixtures()
