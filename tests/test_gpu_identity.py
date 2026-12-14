"""Which device, not just how many: AuCaM names the device it grants (asteer row 192 shape A).

**The defect this closes was measured, not supposed.** AuCaM granted `gpus: 1` and said nothing
about *which*, so the callee picked a device out of its own lineage numbering -- and every inner
IMPRESS campaign numbers its lineages from 0. All seven `md_label` records across three jobs and
three nodes read `cuda_visible_devices: "0"` while the other three devices idled, and two labels
time-sharing one A100 cost **1287.7 / 1309.1 s against 518.8-718.8 s serial, 2.13x**.

**It is AuCaM's call because AuCaM is the only one that knows what else holds a device.** The
assignment travels in the launch CONTEXT and not in `resources`: resource keys are validated
against `RESOURCE_KEYS` and are what a campaign is charged for, and a device identity is neither
a quantity nor a cost.

`_gpu_index_for` is exercised directly against a stand-in rather than through a whole campaign,
because what is being asserted is the allocation rule itself -- who holds what, and what is left.
"""

from __future__ import annotations

from aucam._launching import LaunchMixin


class _Stub(LaunchMixin):
    """The three pieces `_gpu_index_for` reads, and nothing else."""

    def __init__(self, gpus: int, active: dict[str, int] | None = None) -> None:
        class _Budget:
            capacity = {"cpus": 64, "gpus": gpus} if gpus else {"cpus": 64}

        class _Spec:
            budget = _Budget()

        self.spec = _Spec()
        self._wf_gpu = dict(active or {})
        self._active = {k: object() for k in self._wf_gpu}


def test_four_concurrent_gpu_workflows_get_four_different_devices():
    """The whole point: a node of four must be used as four devices, not one."""
    stub = _Stub(gpus=4)
    handed: list[int] = []
    for i in range(4):
        index = stub._gpu_index_for({"cpus": 8, "gpus": 1})
        assert index is not None
        handed.append(index)
        stub._wf_gpu[f"wf{i}"] = index
        stub._active[f"wf{i}"] = object()
    assert sorted(handed) == [0, 1, 2, 3], f"devices collided: {handed}"


def test_a_device_is_reusable_once_its_workflow_has_finished():
    """`_on_done` releases it, so the next launch gets it back rather than piling up."""
    stub = _Stub(gpus=4, active={"a": 0, "b": 1, "c": 2, "d": 3})
    assert stub._gpu_index_for({"gpus": 1}) is None, "a full node must hand out nothing"
    # What `_on_done` does.
    stub._wf_gpu.pop("b")
    del stub._active["b"]
    assert stub._gpu_index_for({"gpus": 1}) == 1


def test_a_workflow_that_asked_for_no_gpu_is_granted_no_device():
    """A CPU-only workflow must not consume a device, and must not be pinned to one."""
    stub = _Stub(gpus=4)
    assert stub._gpu_index_for({"cpus": 8}) is None
    assert stub._gpu_index_for({"cpus": 8, "gpus": 0}) is None


def test_a_campaign_that_declares_no_gpu_capacity_grants_nothing():
    """No `capacity.gpus` means AuCaM cannot know the node's width, so it must not guess."""
    stub = _Stub(gpus=0)
    assert stub._gpu_index_for({"gpus": 1}) is None


def test_an_oversubscribed_node_falls_back_rather_than_colliding_on_purpose():
    """**Returning None is deliberate and is not a silent failure.**

    With every device handed out, the callee's own round-robin is a better answer than a
    collision this function invented -- and overcommit is a legitimate configuration
    (`CampaignBudget.overcommit`), so this is a reachable state rather than a broken one.
    """
    stub = _Stub(gpus=2, active={"a": 0, "b": 1})
    assert stub._gpu_index_for({"gpus": 1}) is None


def test_the_lowest_free_device_is_chosen_so_the_assignment_is_deterministic():
    """A stable rule, so two reads of one log describe the same run."""
    stub = _Stub(gpus=4, active={"a": 1, "b": 3})
    assert stub._gpu_index_for({"gpus": 1}) == 0
    stub._wf_gpu["c"] = 0
    stub._active["c"] = object()
    assert stub._gpu_index_for({"gpus": 1}) == 2
