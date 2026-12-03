"""The replicate spread reaches the record, and is never attached to a value it does not describe.

[145](asteer `plans/BACKLOG.md`), joint 5 of E6's pre-flight and the last of the five.

`write_label_records` is built from `digest.best`, one scalar per metric, so every row reached
the corpus with `sigma=None` and `replicates=1` -- measured, not inferred: the probe read
*"sigma present on 0/120 rows, replicates=[1]"*. **That is the whole stated reason the MD
baseline is three replicates at 5 ns rather than one at 15**: at the same walltime 3 x 5 ns
buys a sigma where 1 x 15 ns buys none, and the project was paying 3x for a number nothing
recorded. Model B's heteroscedastic NLL is fitted against it, and `acquisition.rank` REFUSES a
candidate that has none.

**The sigma cannot come from the digest**, which is why the reader exists:
`md.protocol.as_task_result` reports it under a top-level `sigmas` key and deliberately not as
a metric (*"a sigma describes a distribution, not a molecule"*), only `metrics` become node
properties, and so it reaches no node and no digest. `md_label.json` carries it durably.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
if str(ASD) not in sys.path:
    sys.path.insert(0, str(ASD))

import workflows as asd_workflows  # noqa: E402

pytest.importorskip("asteer.labels")

from asteer.labels import LabelQueue  # noqa: E402

BEST = {"preorg_rmsd": 0.72, "rotamer_entropy": 0.017, "ligand_rmsf": 0.49}
#: `md_replicates`' own default since 2026-11-24, mirroring `md.ensemble.DEFAULT_REPLICATES`.
REPLICATES = 3
#: The artifact's own words at one replica, copied from `md.analysis._measure`.
ONE_REPLICA = ("1 replica: a spread needs two, and a label with no sigma is what "
               "`acquisition.rank` refuses a candidate for")


def _artifact(label_dir: Path, metrics: dict, *, node: str = "probe") -> Path:
    """One `md_label.json` where `workdir_for` puts it: `<label run>/work/md_label_<node>/`."""
    work = label_dir / "work" / f"md_label_{node}"
    work.mkdir(parents=True, exist_ok=True)
    path = work / asd_workflows.MD_ARTIFACT
    path.write_text(json.dumps({"metrics": metrics, "out_dir": str(work)}))
    return path


def _measured(value: float, *, sigma: float | None, n: int, reason: str = "") -> dict:
    """`md.analysis.Measurement`'s shape, as the real artifact carries it."""
    return {"value": value, "sigma": sigma, "unit": "", "n_replicates": n,
            "per_replicate": [value] * max(n, 0), "reason": reason}


def _write(tmp_path: Path, spreads: dict, *, best: dict | None = None) -> dict:
    """Records keyed by metric, as the store holds them."""
    store = tmp_path / "store"
    asd_workflows.write_label_records(
        str(store), dict(best or BEST), design_campaign_id="c", node_id="n1",
        label_dir="/l", spreads=spreads)
    return {rec.metadata["reported_as"]: rec for _, rec in LabelQueue(store).store.after(0)}


# ── the reader ──────────────────────────────────────────────────────────────────────────────


def test_the_spread_is_read_off_the_run_s_own_artifact(tmp_path):
    _artifact(tmp_path, {"preorg_rmsd": _measured(0.72, sigma=0.014, n=REPLICATES)})

    spreads = asd_workflows.read_label_spreads(str(tmp_path))

    assert spreads["preorg_rmsd"]["sigma"] == 0.014
    assert spreads["preorg_rmsd"]["n_replicates"] == REPLICATES


def test_no_artifact_is_an_answer_and_not_a_failure(tmp_path):
    """A mock chain writes none, and a label is a target with or without an error bar."""
    assert asd_workflows.read_label_spreads(str(tmp_path)) == {}
    assert asd_workflows.read_label_spreads("") == {}


def test_two_artifacts_refuse_rather_than_pick(tmp_path):
    """A launch labels ONE design since backlog 141, so two means the assumption is false.

    Choosing between them would file one design's spread against another's measurement, which
    is a worse row than no sigma: a number that looks like evidence and describes a different
    molecule.
    """
    _artifact(tmp_path, {"preorg_rmsd": _measured(0.72, sigma=0.014, n=3)}, node="a")
    _artifact(tmp_path, {"preorg_rmsd": _measured(0.91, sigma=0.020, n=3)}, node="b")

    assert asd_workflows.read_label_spreads(str(tmp_path)) == {}


def test_an_unreadable_artifact_does_not_take_the_label_down(tmp_path):
    """The measurement cost GPU-hours; a malformed diagnostic must not discard it."""
    work = tmp_path / "work" / "md_label_x"
    work.mkdir(parents=True)
    (work / asd_workflows.MD_ARTIFACT).write_text("{not json")

    assert asd_workflows.read_label_spreads(str(tmp_path)) == {}


# ── the record ──────────────────────────────────────────────────────────────────────────────


def test_a_record_carries_the_sigma_and_the_replicate_count(tmp_path):
    """The one-line answer to 145."""
    records = _write(tmp_path, {
        name: _measured(value, sigma=round(abs(value) * 0.02, 6), n=REPLICATES)
        for name, value in BEST.items()})

    assert records
    for metric, rec in records.items():
        assert rec.sigma == pytest.approx(abs(BEST[metric]) * 0.02, rel=1e-3)
        assert rec.replicates == REPLICATES
        assert "no_sigma_reason" not in rec.metadata, "a row with a sigma explains nothing"


def test_one_replica_is_no_sigma_and_the_artifact_s_own_reason(tmp_path):
    """Real, not hypothetical: the MD pilot (job 24534335) ran at one replica.

    `sigma=None` and never 0.0 -- a zero sigma would say *measured, with no uncertainty*,
    which no MD measurement ever is, and `acquisition.rank` would then rank on it.
    """
    records = _write(tmp_path, {
        name: _measured(value, sigma=None, n=1, reason=ONE_REPLICA)
        for name, value in BEST.items()})

    rec = records["preorg_rmsd"]
    assert rec.sigma is None and rec.replicates == 1
    assert rec.metadata["no_sigma_reason"] == ONE_REPLICA


def test_a_sigma_is_never_attached_to_a_value_it_does_not_describe(tmp_path):
    """The guard, and the reason it is not optional.

    `digest.best` takes each objective's best on the front INDEPENDENTLY, so on a multi-node
    front its values can come from different designs (`_best_composite` says so). A sigma from
    one artifact on another design's value would be worse than no sigma at all.
    """
    records = _write(tmp_path, {"preorg_rmsd": _measured(0.91, sigma=0.014, n=REPLICATES)})

    rec = records["preorg_rmsd"]
    assert rec.sigma is None and rec.replicates == 1
    assert "0.91" in rec.metadata["no_sigma_reason"]
    assert "0.72" in rec.metadata["no_sigma_reason"], "both values, so a reader can see the gap"


def test_a_metric_the_artifact_never_reported_says_so(tmp_path):
    records = _write(tmp_path, {"preorg_rmsd": _measured(0.72, sigma=0.014, n=REPLICATES)})

    assert records["preorg_rmsd"].sigma == 0.014
    assert "rotamer_entropy" in records["rotamer_entropy"].metadata["no_sigma_reason"]


def test_no_spreads_at_all_still_writes_every_row(tmp_path):
    """The behaviour before 145, kept as the honest fallback for a chain with no artifact."""
    records = _write(tmp_path, {})

    assert set(records) == set(BEST)
    for rec in records.values():
        assert rec.sigma is None and rec.replicates == 1
        assert rec.metadata["no_sigma_reason"]


def test_the_reader_and_the_writer_meet(tmp_path):
    """End to end over the seam: artifact on disk, through the reader, into the store."""
    _artifact(tmp_path / "labels", {
        name: _measured(value, sigma=0.01, n=REPLICATES) for name, value in BEST.items()})

    spreads = asd_workflows.read_label_spreads(str(tmp_path / "labels"))
    records = _write(tmp_path, spreads)

    assert {rec.sigma for rec in records.values()} == {0.01}
    assert {rec.replicates for rec in records.values()} == {REPLICATES}
