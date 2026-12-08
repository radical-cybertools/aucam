"""Every label record carries a cluster, and the corpus is re-grouped before a round.

[143](asteer `plans/BACKLOG.md`), the AuCaM half. It is the **quiet** joint of E6's pre-flight:
141 and 142 raised, this one does not. `write_label_records` wrote no `metadata["scaffold"]`,
so `scaffold_split` returned `([], [])`, the round published *"no scaffold-cluster split was
possible"*, and `asteer.promotion.decide` refused at its FIRST rule -- `no_heldout_metrics` ->
`INSUFFICIENT_EVIDENCE`. A campaign would run, label, train, publish and promote nothing, which
in a log is indistinguishable from a model that is merely not good enough yet.

The grouping rule is never re-implemented here: `asteer.grouping.group_sequences` decides what
clusters with what, and these tests assert the shape the three repos agree on.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
if str(ASD) not in sys.path:
    sys.path.insert(0, str(ASD))

import controller as asd_controller  # noqa: E402
import workflows as asd_workflows  # noqa: E402

pytest.importorskip("asteer.labels")
pytest.importorskip("impress_a.core.scaffolds")

from asteer.grouping import (  # noqa: E402
    SCAFFOLD_KEY,
    SCAFFOLD_PROPERTY,
    SEQUENCE_KEY,
    SEQUENCE_PROPERTY,
    UNGROUPED_KEY,
)
from asteer.labels import LabelQueue  # noqa: E402
from impress_a.core.artifacts import ArtifactRef, Property, PropertySource  # noqa: E402
from impress_a.core.pareto import Objective  # noqa: E402
from impress_a.core.tree import CampaignTree, DesignNode  # noqa: E402
from impress_a.core.types import ArtifactType  # noqa: E402

PRIMARY = "n_engaged_atoms"
BEST = {"preorg_rmsd": 0.72, "rotamer_entropy": 0.017}
#: Long enough for the 3-mer rule to mean something. `_near` is a point mutation of it.
SEQ = ("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAK"
       "WKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEA")


def _near(seq: str = SEQ, at: int = 40, to: str = "C") -> str:
    return seq[:at] + to + seq[at + 1:]


def _node(nid: str, score: float, *, structure: str = "", sequence: str = SEQ) -> DesignNode:
    node = DesignNode(id=nid)
    src = PropertySource(name="test", authority=1)
    node.properties[PRIMARY] = Property(name=PRIMARY, value=score, source=src)
    if sequence:
        node.properties[SEQUENCE_PROPERTY] = Property(
            name=SEQUENCE_PROPERTY, value=sequence, source=src)
        node.properties[SCAFFOLD_PROPERTY] = Property(
            name=SCAFFOLD_PROPERTY, value=f"sl80-{nid}", source=src)
    if structure:
        node.artifacts[asd_workflows.MEASURED_PORT] = ArtifactRef(
            type=ArtifactType.COMPLEX, path=structure)
    return node


def _tree(nodes: list) -> CampaignTree:
    tree = CampaignTree()
    for node in nodes:
        tree.add(node)
    return tree


def _stage(tmp_path: Path, name: str) -> str:
    stage = tmp_path / "work" / name
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "fastrelax.pdb").write_text("ATOM\n")
    return str(stage / "fastrelax.pdb")


# ── selection: an ungroupable design is never offered ───────────────────────────────────────


def test_a_design_with_no_sequence_is_never_offered_for_labelling(tmp_path):
    """Finding 1, and it is why this is a refusal rather than tidiness.

    `holdout_indices` raises `Ungrouped` if ANY row's group is falsy and ROME's `_build_job`
    keeps an ungrouped row rather than dropping it, so ONE ungrouped record collapses the split
    for the whole corpus. Labelling such a design would spend 0.602-0.793 GPU-h of MD
    (measured, job `24877649`) to destroy the value of every label already bought.
    """
    chosen = asd_workflows.select_designs(
        _tree([_node("ungroupable", 9.0, structure=_stage(tmp_path, "a"), sequence="")]),
        [Objective(name=PRIMARY, direction="maximize")], top_k=4)

    assert chosen == []


def test_the_next_candidate_takes_an_ungroupable_design_s_place(tmp_path):
    """Skipped by name, and the cap is still filled. Not "the top k minus the bad ones"."""
    nodes = [_node("best", 9.0, structure=_stage(tmp_path, "best"), sequence=""),
             _node("second", 8.0, structure=_stage(tmp_path, "second")),
             _node("third", 7.0, structure=_stage(tmp_path, "third"))]

    chosen = asd_workflows.select_designs(
        _tree(nodes), [Objective(name=PRIMARY, direction="maximize")], top_k=2)

    assert [c["node_id"] for c in chosen] == ["second", "third"]


def test_a_selected_design_carries_the_grouping_its_launch_gave_it(tmp_path):
    chosen = asd_workflows.select_designs(
        _tree([_node("n1", 9.0, structure=_stage(tmp_path, "n1"))]),
        [Objective(name=PRIMARY, direction="maximize")], top_k=4)

    assert chosen[0]["sequence"] == SEQ
    assert chosen[0]["scaffold"] == "sl80-n1"


# ── the record: the grouping keys reach the store ───────────────────────────────────────────


def test_a_label_record_carries_the_scaffold_the_split_reads(tmp_path):
    """The one-line answer to 143: `scaffold_split` reads this key and nothing wrote it."""
    asd_workflows.write_label_records(
        str(tmp_path), BEST, design_campaign_id="c", node_id="n1", label_dir="/l",
        sequence=SEQ, scaffold="sl80-x")

    queue = LabelQueue(tmp_path)
    records = [rec for _, rec in queue.store.after(0)]
    assert records
    for rec in records:
        assert rec.metadata[SCAFFOLD_KEY] == "sl80-x"
        assert rec.metadata[SEQUENCE_KEY] == SEQ
        assert rec.metadata["grouping_rule"]


def test_a_record_written_without_a_grouping_says_why_instead_of_claiming_one(tmp_path):
    """Written anyway -- the measurement cost GPU-hours -- with the failure IN the record."""
    asd_workflows.write_label_records(
        str(tmp_path), BEST, design_campaign_id="c", node_id="n1", label_dir="/l")

    rec = LabelQueue(tmp_path).store.read(1, "n1-preorg_rmsd")
    assert SCAFFOLD_KEY not in rec.metadata and SEQUENCE_KEY not in rec.metadata
    assert SEQUENCE_PROPERTY in rec.metadata[UNGROUPED_KEY]


def test_a_cluster_with_no_sequence_is_refused_and_not_copied_onto_the_label(tmp_path):
    """A cluster id that cannot be recomputed would be a permanent, unverifiable group id."""
    asd_workflows.write_label_records(
        str(tmp_path), BEST, design_campaign_id="c", node_id="n1", label_dir="/l",
        scaffold="sl80-orphan")

    rec = LabelQueue(tmp_path).store.read(1, "n1-preorg_rmsd")
    assert SCAFFOLD_KEY not in rec.metadata
    assert "never be recomputed" in rec.metadata[UNGROUPED_KEY]


def test_the_written_grouping_survives_a_corpus_regrouping(tmp_path):
    """End to end over the two repos' halves: write per launch, then re-group corpus-wide.

    Two launches gave the same chemistry two ids. After the pass there is one, and it is the
    content-addressed id the rule produces -- not either launch's.
    """
    from asteer.labels import regroup

    asd_workflows.write_label_records(
        str(tmp_path), BEST, design_campaign_id="c1", node_id="n1", label_dir="/l",
        sequence=SEQ, scaffold="sl80-launch1")
    asd_workflows.write_label_records(
        str(tmp_path), BEST, design_campaign_id="c2", node_id="n2", label_dir="/l",
        sequence=_near(), scaffold="sl80-launch2")

    pass_ = regroup(tmp_path)

    assert pass_.groups == 1 and pass_.fully_grouped
    clusters = {rec.metadata[SCAFFOLD_KEY] for _, rec in LabelQueue(tmp_path).store.after(0)}
    assert len(clusters) == 1
    assert clusters.isdisjoint({"sl80-launch1", "sl80-launch2"})


# ── the controller: once per round-asking pass ──────────────────────────────────────────────


def _controller(tmp_path, **kw) -> asd_controller.AsdController:
    return asd_controller.AsdController(asd_controller.AsdPolicy(
        label_store=str(tmp_path), surrogates=["pocket_preorg", "lig_anchor"],
        min_labels_per_round=2, **kw))


def test_the_controller_regroups_the_corpus_before_it_asks_for_a_round(tmp_path, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(
        "asteer.labels.regroup",
        lambda root, **kw: seen.append(str(root)) or _pass())

    ctrl = _controller(tmp_path)
    ctrl.labels_written = 4
    res = asd_controller.PolicyResult()
    ctrl._request_rounds(res)

    assert sorted(r.workflow_type for r in res.launch_requests) == [
        "train_lig_anchor", "train_pocket_preorg"]
    assert seen == [str(tmp_path)], "corpus-wide, so once -- not once per model"


def test_no_round_due_means_no_regrouping(tmp_path, monkeypatch):
    """A pass over the store costs a read of every record; it is a round's cost, not a poll's."""
    seen: list[str] = []
    monkeypatch.setattr("asteer.labels.regroup",
                        lambda root, **kw: seen.append(str(root)) or _pass())

    ctrl = _controller(tmp_path)
    ctrl.labels_written = 1
    ctrl._request_rounds(asd_controller.PolicyResult())

    assert seen == []


def test_a_regrouping_that_fails_does_not_cost_the_round(tmp_path, monkeypatch):
    """A round on a stale grouping beats no round: the labels are bought either way."""
    def boom(root, **kw):
        raise OSError("the store is unreadable")

    monkeypatch.setattr("asteer.labels.regroup", boom)

    ctrl = _controller(tmp_path)
    ctrl.labels_written = 4
    res = asd_controller.PolicyResult()
    ctrl._request_rounds(res)

    assert sorted(r.workflow_type for r in res.launch_requests) == [
        "train_lig_anchor", "train_pocket_preorg"]


def test_no_label_store_is_logged_and_not_refused(tmp_path):
    """A campaign with no store writes no labels either, so there is nothing to re-group."""
    ctrl = asd_controller.AsdController(asd_controller.AsdPolicy(
        surrogates=["pocket_preorg"], min_labels_per_round=2))
    ctrl.labels_written = 4
    res = asd_controller.PolicyResult()
    ctrl._request_rounds(res)

    assert [r.workflow_type for r in res.launch_requests] == ["train_pocket_preorg"]


def _pass():
    from asteer.labels import RegroupPass
    return RegroupPass(rule="single-linkage-0.80", threshold=0.8, records=4, sequenced=4,
                       groups=2, usable_groups=0, reassigned=1)
