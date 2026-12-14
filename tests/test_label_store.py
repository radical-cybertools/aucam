"""The link backlog 127 found missing: a measured label a trainer can actually read.

**The campaign wrote one store and the trainers read another.** `records.jsonl` is this
campaign's own provenance of labelled designs (`campaigns/asd_campaign/records.py`); the three
ROME surrogates read `LabelCorpus(label_root, model_id)`, which wraps
`asteer.labels.LabelQueue` (`ROME/examples/impress/small_molecule_binding/corpus.py`). A grep
for `asteer.labels` under `campaign_manager` was **zero hits** before this episode — so with
the campaign's own training round retired, "ROME is the only publisher" would have meant ROME
publishing nothing.

Nothing here mocks the queue. `LabelQueue` is `asteer`'s, and the consumer side is exercised
through the real `LabelCorpus` when ROME is importable, which is the only check that says the
two sides agree about a layout rather than about a docstring.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
if str(ASD) not in sys.path:
    sys.path.insert(0, str(ASD))

import workflows as asd_workflows  # noqa: E402

pytest.importorskip("asteer.labels")

from asteer.labels import LabelQueue  # noqa: E402
from asteer.labels_workflow import PROPERTY_FOR_METRIC  # noqa: E402

#: What an MD label chain reports, as `digest.best` hands it over. Three measured quantities
#: and two that are not: `induced_fit_risk` is the campaign's declared composite OF the three
#: and supersedes nothing, and `final_score` is the digest's own progress.
MD_BEST = {
    "preorg_rmsd": 0.72,
    "rotamer_entropy": 0.017,
    "ligand_rmsf": 0.49,
    "induced_fit_risk": 0.39,
    "final_score": 0.5,
}


def _write(tmp_path: Path, best: dict, **kw) -> list[dict]:
    kw.setdefault("design_campaign_id", "design-abc123")
    kw.setdefault("node_id", "wf-7")
    kw.setdefault("label_dir", str(tmp_path / "runs" / "label-1"))
    return asd_workflows.write_label_records(str(tmp_path / "labels"), best, **kw)


def test_one_record_per_measured_metric_and_none_for_the_composite(tmp_path):
    """Criterion 4, and the discrimination is the point.

    One MD run yields THREE records and not one, because `LabelRecord.property_name` is what
    each corpus filters on: Model B trains on `preorg_rmsd` and Model C on `dg_corrected`, so a
    single row per label run could only ever feed one of them. And the composite is not written
    at all -- it has no property to supersede, and a row claiming to measure
    `induced_fit_risk` would be a row no trainer declares a target for.
    """
    written = _write(tmp_path, MD_BEST)
    assert {w["property_name"] for w in written} == {
        "preorg_rmsd", "rotamer_entropy", "ligand_rmsf"
    }
    assert len(written) == 3
    assert "induced_fit_risk" not in {w["property_name"] for w in written}


def test_the_abfe_metric_is_written_under_the_property_it_supersedes(tmp_path):
    """`dg_abfe` is what ATM reports; `dg_corrected` is what Model C commits to, and the
    mapping is the only place that correspondence is written (item 36). A row stored under the
    tool's name would be a row Model A and Model C both fail to find."""
    written = _write(tmp_path, {"dg_abfe": -8.4, "dg_sem": 0.3})
    assert [(w["property_name"], w["value"]) for w in written] == [("dg_corrected", -8.4)]
    record = LabelQueue(str(tmp_path / "labels")).store.read(1, written[0]["label_id"])
    assert record.units == "kcal/mol"
    assert record.kind.value == "abfe"
    assert record.metadata["reported_as"] == "dg_abfe", (
        "the tool's own name is kept in metadata: the property is what a corpus filters on, "
        "and what was actually measured is what a reader six weeks later needs"
    )


def test_a_metric_with_no_property_is_skipped_and_not_renamed(tmp_path):
    """Criterion 6. `UningestableMetric` exists because the alternatives are worse: a guessed
    name is a column nobody can account for, and a zero is a measurement nobody made."""
    written = _write(tmp_path, {"final_score": 0.5, "front_size": 3, "dg_lcb": -9.0})
    assert written == []
    assert "dg_lcb" not in PROPERTY_FOR_METRIC, (
        "a posterior is never ingestable: a 'measured' dg_lcb would redefine what item 14 "
        "ranks on"
    )


def test_a_non_numeric_value_is_skipped_rather_than_coerced(tmp_path):
    assert _write(tmp_path, {"preorg_rmsd": None}) == []
    assert _write(tmp_path, {"preorg_rmsd": True}) == [], (
        "a bool is an int in Python and would have been written as 1.0 angstrom"
    )


def test_every_record_names_its_design_and_its_job(tmp_path):
    """Criterion 7: every claim in this project names its job, and a label with neither is
    unauditable. `node_id` is the design WORKFLOW's id, which is the finest identity this path
    has -- the label chain runs over one design campaign's whole output directory."""
    written = _write(tmp_path, {"preorg_rmsd": 0.72}, source_job_id="24782594",
                     protocol="asd-labels-md.yaml")
    queue = LabelQueue(str(tmp_path / "labels"))
    record = queue.store.read(1, written[0]["label_id"])
    assert record.design_campaign_id == "design-abc123"
    assert record.node_id == "wf-7"
    assert record.source_job_id == "24782594"
    assert record.protocol == "asd-labels-md.yaml"
    assert record.produced_at.endswith("+00:00"), "UTC, so two machines' labels order"


def test_a_relabelled_design_is_a_duplicate_and_not_a_failure(tmp_path):
    """The store is what enforces the deterministic id, and it RAISES -- which this episode
    found by writing the test.

    `LabelStore.write` refuses an id it already holds: *"the store is a corpus, so a second
    copy would weight one measurement twice"*. AuCaM retries a transient workflow failure, so
    a retry that let that reach the caller would log a wiring fault over a measurement already
    safely in the corpus. It is recorded as a duplicate instead, and the store still holds one.
    """
    first = _write(tmp_path, {"preorg_rmsd": 0.72})
    second = _write(tmp_path, {"preorg_rmsd": 0.72})
    assert [w["label_id"] for w in first] == ["wf-7-preorg_rmsd"]
    assert first[0].get("duplicate") is None and second[0]["duplicate"] is True
    assert second[0]["seq"] is None, "nothing was appended the second time"
    assert len(LabelQueue(str(tmp_path / "labels")).store.entries()) == 1


def test_three_metrics_from_one_run_do_not_collide(tmp_path):
    written = _write(tmp_path, MD_BEST)
    assert len({w["label_id"] for w in written}) == 3


def test_a_rome_corpus_reads_what_the_campaign_wrote(tmp_path):
    """Criterion 5, and the only check that the two sides agree about a LAYOUT.

    `LabelCorpus` is ROME's, `LabelQueue` is asteer's, and the campaign writes through the
    second. `take` then `commit` is the split that lets a crash replay a round, and after it
    the consumer owes nothing -- which is what "the trainer can read this" means operationally.
    """
    pytest.importorskip("numpy")
    rome_smb = Path(__file__).resolve()
    for parent in rome_smb.parents:
        candidate = parent / "ROME" / "examples" / "impress" / "small_molecule_binding"
        if candidate.is_dir():
            sys.path.insert(0, str(candidate))
            break
    else:
        pytest.skip("the ROME checkout is not beside this repo")
    corpus_mod = pytest.importorskip("corpus")

    _write(tmp_path, MD_BEST)
    corpus = corpus_mod.LabelCorpus(str(tmp_path / "labels"), "pocket_preorg", fraction=1.0)
    owed = corpus.owed()
    assert len(owed) == 3, "all three MD rows are owed to a consumer that has taken nothing"
    batch = corpus.take()
    corpus.commit(batch)
    assert corpus.owed() == [], "commit leaves nothing owed"
    # A second consumer is owed the same rows: one `LabelRecord` feeds both corpora (CON-7),
    # and the `Consumed` sets are per model rather than one watermark over the store.
    assert len(corpus_mod.LabelCorpus(str(tmp_path / "labels"), "aff_delta").owed()) == 3
