"""What a policy cycle does must not grow with every workflow that ever finished.

These count work instead of timing it, so a busy machine does not fail them.
"""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

from aucam import (
    AllocationRecord,
    CampaignBudget,
    CampaignController,
    CampaignSpec,
    WorkflowConfig,
)
from aucam import checkpoint as ckpt_mod
from aucam.budget import BudgetAllocator
from aucam.campaign import _CampaignInstance
from aucam.checkpoint import _from_json, serialize_checkpoint


async def _work(flow) -> None: ...


def _instance(n: int, telemetry=None) -> _CampaignInstance:
    spec = CampaignSpec(
        name="long",
        budget=CampaignBudget(1, 1),
        controller=CampaignController(),
        workflows=[WorkflowConfig(name="w", workflow=_work, spending_limit={"cpu_hours": 1.0})],
    )
    inst = _CampaignInstance(spec=spec, allocator=BudgetAllocator(), flow=None, telemetry=telemetry)
    for i in range(n):
        rec = AllocationRecord(
            workflow_id=f"long.w.{i}",
            workflow_type="w",
            outcome="completed",
            wall_time_s=1.5,
            spending_limit={"cpu_hours": 1.0},
            spent={"cpu_hours": 0.5},
            source=f'an "odd"\n  "allocations": [],{i}',
        )
        inst._allocations.append(rec)
        inst._alloc_by_id[rec.workflow_id] = rec
        inst._dep_triggered.add((rec.workflow_id, "w"))
    return inst


def _plain(ckpt) -> dict:
    """The checkpoint as it was written before its long lists were kept as text."""
    return json.loads(json.dumps(dataclasses.asdict(ckpt), default=ckpt_mod._json_default))


def test_the_checkpoint_says_the_same_as_before() -> None:
    for n in (0, 1, 5):
        ckpt = _instance(n)._build_checkpoint()
        text = serialize_checkpoint(ckpt)
        assert json.loads(text) == _plain(ckpt)
        assert list(json.loads(text)) == [f.name for f in dataclasses.fields(ckpt)]
        # Also for one that was read from disk, where the records are plain dicts.
        again = _from_json(json.loads(text))
        assert json.loads(serialize_checkpoint(again)) == _plain(again)


def test_only_records_that_changed_are_converted_again(monkeypatch) -> None:
    inst = _instance(50)
    converted: list[str] = []
    real = ckpt_mod.asdict

    def counting(obj):
        if isinstance(obj, AllocationRecord):
            converted.append(obj.workflow_id)
        return real(obj)

    monkeypatch.setattr(ckpt_mod, "asdict", counting)

    def cycle() -> tuple[list[dict], list[dict]]:
        converted.clear()
        obs = inst._allocation_dicts()
        return obs, json.loads(serialize_checkpoint(inst._build_checkpoint()))["allocations"]

    obs, saved = cycle()
    assert len(converted) == 50 and obs == saved
    obs, saved = cycle()
    assert converted == [] and obs == saved

    # Credit that arrives late reaches both.
    inst._credit("long.w.7", 2.0)
    obs, saved = cycle()
    assert converted == ["long.w.7"]
    assert obs[7]["credit"] == saved[7]["credit"] == 2.0


def test_a_controller_may_change_the_list_it_is_given() -> None:
    inst = _instance(3)
    obs = inst._allocation_dicts()
    obs[0]["credit"] = 99.0
    obs[1]["mine"] = True
    obs.pop()
    again = inst._allocation_dicts()
    assert [r["credit"] for r in again] == [0.0, 0.0, 0.0] and "mine" not in again[1]


class _Log(list):
    """An event log that counts the events read from it."""

    read = 0

    def __getitem__(self, key):
        got = super().__getitem__(key)
        self.read += len(got) if isinstance(key, slice) else 1
        return got

    def __iter__(self):
        self.read += len(self)
        return super().__iter__()

    def __reversed__(self):
        self.read += len(self)
        return super().__reversed__()


def _node(name: str, cpu: float):
    return SimpleNamespace(
        event_type="ResourceUpdate", backend="b", node_id=name, cpu_percent=cpu, event_time=0.0
    )


def test_each_telemetry_event_is_read_once() -> None:
    log = _Log([_node("n1", 1.0), _node("n2", 2.0)] + [_node("n1", 3.0)] * 100)
    inst = _instance(0, telemetry=SimpleNamespace(_event_log=log))

    def use() -> dict[str, float]:
        nodes = inst._collect_telemetry().node_resources
        return {k: v.cpu_percent for k, v in nodes.items()}

    assert use() == {"b/n1": 3.0, "b/n2": 2.0}
    log.read = 0
    log.append(_node("n2", 7.0))
    assert use() == {"b/n1": 3.0, "b/n2": 7.0}  # n1 has no new event, and is still known
    assert log.read == 1

    log[:] = [_node("n3", 5.0)]  # started again
    assert use() == {"b/n3": 5.0}


def test_a_profile_reads_only_the_events_since_the_launch() -> None:
    def event(kind: str, t: float, **kw):
        return SimpleNamespace(event_type=kind, event_time=t, **kw)

    before = [_node("n1", 99.0)] * 1000
    since = [
        event("TaskStarted", 10.0, task_id="long.w.1"),
        event("ResourceUpdate", 11.0, node_id="n1", cpu_percent=40.0),
        event("TaskCompleted", 12.0, task_id="long.w.1"),
    ]
    log = _Log(before + since)
    tel = SimpleNamespace(_event_log=log)
    inst = _instance(0, telemetry=tel)
    log.read = 0
    part = inst._correlate_from_jsonl("long.w.1", 2.0, tel, events_from=len(before))
    assert log.read <= 2 * len(since) and part
    assert part == inst._correlate_from_jsonl("long.w.1", 2.0, tel)
