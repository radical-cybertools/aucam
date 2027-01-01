"""demo_campaign and ddsim_aucam report the CPUs a run uses, not what it was given.

AuCaM learns a type's resources from cpus_in_use, plus 25 %: a run that reports
what it was given is given more every time.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from aucam import WorkflowResult

CAMPAIGNS = Path(__file__).resolve().parents[1] / "campaigns"


def _load(campaign: str, module: str):
    """A campaign's module by path: their names repeat, so nothing is cached."""
    folder = CAMPAIGNS / campaign
    spec = importlib.util.spec_from_file_location(f"{campaign}_{module}", folder / f"{module}.py")
    mod = importlib.util.module_from_spec(spec)
    before = set(sys.modules)
    sys.path.insert(0, str(folder))
    sys.modules[spec.name] = mod  # dataclasses look their module up
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(folder))
        for name in set(sys.modules) - before:
            if str(folder) in str(getattr(sys.modules[name], "__file__", None)):
                del sys.modules[name]
    return mod


class Reports:
    """A reporter that keeps the metrics it is sent."""

    wf_id = "campaign.sim.0001"

    def __init__(self) -> None:
        self.metrics: list[dict] = []

    async def emit(self, *, score=None, metrics=None, iteration=0) -> None:
        self.metrics.append(metrics)

    async def poll(self) -> None:
        return None


FLOW = SimpleNamespace(function_task=lambda fn: fn)


@pytest.mark.parametrize(
    ("given", "overuse", "in_use"),
    [(2, False, 2), (3, False, 2), (1, False, 1), (3, True, 4), (10, True, 4)],
)
def test_demo_reports_what_the_sim_uses(monkeypatch, given, overuse, in_use) -> None:
    mod = _load("demo_campaign", "run_campaign")
    monkeypatch.setattr(mod, "STEP_S", 0)
    sim = mod.make_sim(
        "precise", steps=2, step_cpu_h=0.0, p_converge=1.0, cpus=2, overuse_cpus=overuse
    )
    reports = Reports()
    asyncio.run(sim(FLOW, reports, {"resources": {"cpus": given}}))
    assert {m["cpus_in_use"] for m in reports.metrics} == {in_use}


def test_ddsim_reports_and_charges_the_cpus_it_uses(monkeypatch) -> None:
    mod = _load("ddsim_aucam", "workflows")

    class Pipeline:
        """Stands in for DeepDriveSim: reports once, after an hour."""

        sim_predictions: dict = {}
        completed_sims = ["s0"]
        total_num_sim = 1

        def __init__(self, score_cb, **kw) -> None:
            self.score_cb = score_cb

        async def start(self) -> None:
            clock[0] += 3600.0
            await self.score_cb(0.5, 1)

        async def close(self) -> None:
            pass

    clock = [0.0]
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(mod, "_ddsim_root", lambda: Path("."))
    monkeypatch.setattr(mod, "_get_adapted_class", lambda: Pipeline)
    worker = mod.make_miniapps_worker({"total_num_sim": 1}, cpus=4)
    reports = Reports()
    asyncio.run(worker(FLOW, reports, {"resources": {"cpus": 10}}))  # given more than it uses
    assert [m["cpus_in_use"] for m in reports.metrics] == [4, 4]
    assert [m["cpu_hours"] for m in reports.metrics] == [4.0, 4.0]  # one hour on 4 CPUs


def test_ddsim_without_a_prediction_reports_no_score(monkeypatch) -> None:
    """The score is an error, lower is better: a made-up one could be listed as best."""
    mod = _load("ddsim_aucam", "workflows")

    class Pipeline:
        sim_predictions: dict = {}
        completed_sims = ["s0"]
        total_num_sim = 1

        def __init__(self, **kw) -> None: ...

        async def start(self) -> None: ...

        async def close(self) -> None: ...

    monkeypatch.setattr(mod, "_ddsim_root", lambda: Path("."))
    monkeypatch.setattr(mod, "_get_adapted_class", lambda: Pipeline)
    reports = Reports()
    worker = mod.make_miniapps_worker({"total_num_sim": 1}, cpus=4)
    asyncio.run(worker(FLOW, reports, {"resources": {"cpus": 4}}))
    assert [m["score"] for m in reports.metrics] == [None]

    # And the controller does not rank it.
    controller = _load("ddsim_aucam", "controller")
    source = [n for n in vars(controller) if n.endswith("Controller") and n != "CampaignController"]
    ctl = getattr(controller, source[0])()
    wf_type = ctl.WORKFLOW_TYPES[0]
    ctl.on_complete(
        WorkflowResult(f"c.{wf_type}.1", wf_type, 0, 1.0, final_metrics=reports.metrics[-1])
    )
    assert ctl.completed == {wf_type: 1}
    assert ctl.get_summary()[wf_type]["best"] is None
