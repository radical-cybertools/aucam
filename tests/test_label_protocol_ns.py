"""The leg length reaches the record, off the artifact and never by assumption.

[186](asteer `plans/BACKLOG.md`) step 4. `LabelRecord.protocol` holds a mutable PATH --
`campaigns/asd-labels-md-shakedown.yaml` -- which is byte-identical on a 1 ns record and a 5 ns
one, so a pooled corpus could not prove its own commensurability, and this project's rule is
that a corpus mixing the two is not a corpus. The number was only ever in `md_label.json`'s
`ns_per_leg`, beside the run rather than on the record, so proving it needed a probe AND a
surviving run root.

**The property that matters most here is the REFUSAL.** `None` means "not recorded" and must
never become "assume 1 ns": defaulting is exactly how a 5 ns label would enter a 1 ns corpus
unnoticed, and it would look like evidence. So every unreadable shape is tested, not just the
happy one.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
sys.path.insert(0, str(ASD))

workflows = pytest.importorskip("workflows", reason="the asd_campaign package is not importable")
pytest.importorskip("aucam", reason="the aucam checkout is not installed")


def _artifact(root: Path, ns, *, name: str = "md_label.json") -> Path:
    """One `md_label.json` where the reader's own `rglob` will find it."""
    d = root / "work" / "md_label_r0001_l0_s0_md_label"
    d.mkdir(parents=True, exist_ok=True)
    payload = {"metrics": {"ligand_rmsf": {"value": 1.0}}}
    if ns is not _ABSENT:
        payload["ns_per_leg"] = ns
    (d / name).write_text(json.dumps(payload))
    return d / name


_ABSENT = object()


def test_the_leg_length_is_read_off_the_artifact(tmp_path):
    _artifact(tmp_path, {"apo": 1.0, "holo": 1.0})
    assert workflows.read_label_protocol_ns(str(tmp_path)) == {"apo": 1.0, "holo": 1.0}


def test_a_five_nanosecond_artifact_reads_as_five(tmp_path):
    """Not a tautology: it is the case the whole field exists to keep separable."""
    _artifact(tmp_path, {"apo": 5.0, "holo": 5.0})
    assert workflows.read_label_protocol_ns(str(tmp_path)) == {"apo": 5.0, "holo": 5.0}


@pytest.mark.parametrize("ns, why", [
    (_ABSENT, "no ns_per_leg key at all"),
    ({}, "an empty mapping"),
    ({"apo": "one"}, "a non-numeric ns"),
    ({"apo": 0}, "a zero ns"),
    ({"apo": -1.0}, "a negative ns"),
    ("1.0", "a scalar where a per-leg mapping belongs"),
])
def test_an_unreadable_leg_length_is_unrecorded_and_never_defaulted(tmp_path, ns, why):
    """THE TEST THIS FILE EXISTS FOR.

    Each of these must come back `None`. A default of 1.0 here would put an unprovable record
    into a corpus wearing a protocol it never demonstrated.
    """
    _artifact(tmp_path, ns)
    assert workflows.read_label_protocol_ns(str(tmp_path)) is None, (
        f"{why} produced a leg length instead of None; a record that cannot prove its "
        f"protocol must say so")


def test_no_artifact_and_no_directory_are_both_unrecorded(tmp_path):
    assert workflows.read_label_protocol_ns(str(tmp_path / "nope")) is None
    assert workflows.read_label_protocol_ns(str(tmp_path)) is None   # exists, holds nothing
    assert workflows.read_label_protocol_ns("") is None


def test_two_artifacts_refuse_rather_than_pick(tmp_path):
    """A launch labels ONE design since item 141, so two artifacts mean the assumption the
    reader rests on is false. Picking one would file one design's protocol against another's
    measurement -- the same reasoning `read_label_spreads` already carries.
    """
    _artifact(tmp_path, {"apo": 1.0, "holo": 1.0})
    second = tmp_path / "work" / "md_label_r0002_l0_s0_md_label"
    second.mkdir(parents=True)
    (second / "md_label.json").write_text(json.dumps({"ns_per_leg": {"apo": 5.0, "holo": 5.0}}))
    assert workflows.read_label_protocol_ns(str(tmp_path)) is None


def test_the_shipped_writer_puts_the_leg_length_on_every_record(tmp_path):
    """End to end through `write_label_records`, which is what production calls.

    Asserts the value lands on the stored JSON, because that -- not the in-memory object -- is
    what a pooled corpus reads six weeks later.
    """
    from aucam import __name__ as _  # noqa: F401  (the importorskip above is the real guard)

    store = tmp_path / "store"
    written = workflows.write_label_records(
        str(store),
        {"ligand_rmsf": 1.25},
        design_campaign_id="asd-smb-test",
        node_id="n000001-test",
        label_dir=str(tmp_path / "labels"),
        protocol="campaigns/asd-labels-md-shakedown.yaml",
        source_job_id="99999999",
        protocol_ns={"apo": 1.0, "holo": 1.0},
    )
    assert written, "the writer recorded nothing, so this test asserts nothing"
    on_disk = [json.loads(p.read_text()) for p in sorted(store.glob("*.json"))]
    assert on_disk, f"no record reached {store}"
    for rec in on_disk:
        assert rec.get("ns_per_leg") == {"apo": 1.0, "holo": 1.0}, (
            "the leg length did not reach the stored record, so a pooled corpus still cannot "
            "prove its own commensurability")


def test_the_writer_leaves_it_unrecorded_when_nobody_passes_one(tmp_path):
    """A mock chain writes no artifact, and that must produce an honest record rather than
    a confident one."""
    store = tmp_path / "store"
    workflows.write_label_records(
        str(store),
        {"ligand_rmsf": 1.25},
        design_campaign_id="asd-smb-test",
        node_id="n000002-test",
        label_dir=str(tmp_path / "labels"),
        protocol="campaigns/asd-labels-md-shakedown.yaml",
    )
    for p in sorted(store.glob("*.json")):
        assert json.loads(p.read_text()).get("ns_per_leg") is None
