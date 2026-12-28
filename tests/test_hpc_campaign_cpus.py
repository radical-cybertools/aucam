"""hpc_campaign reports the CPUs it uses, not the CPUs it was given."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HPC = Path(__file__).resolve().parents[1] / "campaigns" / "hpc_campaign"


@pytest.fixture
def workflows():
    spec = importlib.util.spec_from_file_location("hpc_workflows", HPC / "workflows.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _in_use(mod, given: float) -> float:
    return mod.RunBudget({"resources": {"cpus": given}}, "sim_worker").metrics()["cpus_in_use"]


def test_a_larger_allocation_is_not_reported_as_use(workflows) -> None:
    workflows.configure(cpus_used={"sim_worker": 4.0})
    assert _in_use(workflows, 4) == 4
    assert _in_use(workflows, 5) == 4  # what AuCaM gives after learning: 4 + 25 %
    assert _in_use(workflows, 2) == 2  # never more than it was given


def test_overuse_is_twice_what_it_is_built_for(workflows) -> None:
    workflows.configure(cpus_used={"sim_worker": 4.0}, respect_resources={"sim_worker": False})
    assert _in_use(workflows, 4) == _in_use(workflows, 10) == 8
