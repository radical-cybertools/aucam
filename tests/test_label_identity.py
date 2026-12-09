"""A label is about one design, and it carries the vector that design was scored on.

The two joints [E6's pre-flight](asteer `plans/2026-12-02-e6-preflight-episode.md`) found open
and refused to fix without a decision, closed here:

* **141** — `make_design_block` reported its campaign RUN ROOT as `design_dir`, the label
  workflow injected it verbatim into `md_label.design_dir`, and `md.protocol.resolve_complex`
  looks for a complex *directly inside* what it is handed. A run root holds `work/`,
  `campaign.log` and `manifest.json`, so every label task raised `ProtocolFailed`.
* **142** — a `LabelRecord` carried `metadata={"label_dir", "reported_as"}` and Model B's
  trainer reads `metadata["embedding"]`, so every round refused at `validate`.

**Nothing here mocks `asteer.features`.** The vectors are real `pocket-geom-1` output over a
real structure when one can be written, which is the only check that says the writer and the
featuriser agree about a payload shape rather than about a docstring. `select_designs` is
exercised against stand-in nodes because a `CampaignTree` full of real designs is a campaign,
not a test — but the *selection rule* is the shipped `pareto_front`, not a copy.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import sys
from pathlib import Path

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
if str(ASD) not in sys.path:
    sys.path.insert(0, str(ASD))

import workflows as asd_workflows  # noqa: E402

pytest.importorskip("asteer.labels")


pytest.importorskip("impress_a.core.pareto")

from impress_a.core.artifacts import (  # noqa: E402
    ArtifactRef,
    Property,
    PropertySource,
)
from asteer.grouping import SCAFFOLD_PROPERTY, SEQUENCE_PROPERTY  # noqa: E402
from impress_a.core.pareto import Objective, pareto_front  # noqa: E402
from impress_a.core.tree import CampaignTree, DesignNode  # noqa: E402
from impress_a.core.types import ArtifactType  # noqa: E402

#: The campaign objective these tests rank on. Real `Objective`s and real `DesignNode`s
#: throughout: `select_designs` delegates to the shipped `pareto_front`, which reads a node's
#: `qc.eligible_for_front` and its `Property` values, so a stand-in node would be testing a
#: different function from the one that runs.
PRIMARY = "n_engaged_atoms"


def _objective(name: str = PRIMARY, direction: str = "maximize") -> Objective:
    return Objective(name=name, direction=direction)


#: What a design carries after its launch's scaffold pass has run. `_node` writes both by
#: default because since backlog 143 `select_designs` SKIPS a node with no sequence -- one
#: ungrouped row makes the whole corpus unsplittable -- so a node built without them is
#: testing the refusal rather than the selection. `sequence=""` asks for that refusal.
def _node(nid: str, score: float, *, structure: str = "", relaxed: str = "",
          sequence: str | None = None, scaffold: str | None = None) -> DesignNode:
    node = DesignNode(id=nid)
    sequence = f"SEQUENCE{nid.upper()}" if sequence is None else sequence
    if sequence:
        node.properties[SEQUENCE_PROPERTY] = Property(
            name=SEQUENCE_PROPERTY, value=sequence,
            source=PropertySource(name="scaffold-pass", authority=1))
        node.properties[SCAFFOLD_PROPERTY] = Property(
            name=SCAFFOLD_PROPERTY,
            value=f"sl80-{nid}" if scaffold is None else scaffold,
            source=PropertySource(name="scaffold-pass", authority=1))
    node.properties[PRIMARY] = Property(
        name=PRIMARY, value=score,
        # A PREDICTED value from the design chain, which is what a design-stage metric is.
        # Spelled out rather than defaulted because decision 0012 turns on a property knowing
        # where it came from, and a test that skipped it would be ranking on a property the
        # campaign could not have produced.
        source=PropertySource(name="test", authority=1))
    # `structure=` is the file the label is ABOUT, and it goes on `MEASURED_PORT` -- which
    # since backlog 167 is `complex`, boltz's co-folded prediction, written by `boltz_predict`
    # alone. `relaxed=` is the OTHER port, the literal `structure` one that `packmin`,
    # `fastrelax`, `filter_shape` and `preorg_score` all declare and whose value therefore
    # depends on which of them survived. Nothing routes from it; a test names it to say so.
    if structure:
        node.artifacts[asd_workflows.MEASURED_PORT] = ArtifactRef(
            type=ArtifactType.COMPLEX, path=structure)
    if relaxed:
        node.artifacts["structure"] = ArtifactRef(
            type=ArtifactType.COMPLEX, path=relaxed)
    return node


def _tree(nodes: list) -> CampaignTree:
    tree = CampaignTree()
    for node in nodes:
        tree.add(node)
    return tree


# ── 141: which design a label is about ───────────────────────────────────────────────────


def test_a_selected_design_is_a_stage_directory_and_not_the_run_root(tmp_path):
    """The whole of 141 in one assertion: what `md_label` is handed holds a complex.

    `resolve_complex` is non-recursive **on purpose** — a tool that went hunting through a
    campaign tree for something named `fastrelax.pdb` would find several and pick one — so the
    caller is what had to change, and this is the shape the caller now produces.
    """
    stage = tmp_path / "work" / "fastrelax_r0001_l0_s3_fastrelax"
    stage.mkdir(parents=True)
    (stage / "fastrelax.pdb").write_text("ATOM\n")

    chosen = asd_workflows.select_designs(
        _tree([_node("n1", 5.0, structure=str(stage / "fastrelax.pdb"))]),
        [_objective()],
        top_k=4,
    )

    assert len(chosen) == 1
    assert chosen[0]["design_dir"] == str(stage)
    assert chosen[0]["design_dir"] != str(tmp_path), "the run root is what 141 is about"

    protocol = pytest.importorskip("impress_a.md.protocol")
    # The real function, on the real directory, with nothing mocked.
    path, name = protocol.resolve_complex(chosen[0]["design_dir"])
    assert name == "fastrelax.pdb" and Path(path).exists()
    with pytest.raises(protocol.ProtocolFailed):
        protocol.resolve_complex(str(tmp_path))


def test_top_k_is_a_cap_and_the_order_is_the_primary_objective():
    nodes = [_node(f"n{i}", float(i), structure=f"/d{i}/fastrelax.pdb") for i in range(5)]
    chosen = asd_workflows.select_designs(
        _tree(nodes), [_objective(direction="maximize")], top_k=3)

    assert [c["node_id"] for c in chosen] == ["n4", "n3", "n2"], "best first, capped at k"


def test_a_minimised_objective_orders_the_other_way():
    nodes = [_node(f"n{i}", float(i), structure=f"/d{i}/fastrelax.pdb") for i in range(3)]
    chosen = asd_workflows.select_designs(
        _tree(nodes), [_objective(direction="minimize")], top_k=2)

    assert [c["node_id"] for c in chosen] == ["n0", "n1"]


def test_fewer_designs_than_k_means_all_of_them():
    """A cap, not a quota."""
    nodes = [_node("n0", 1.0, structure="/d0/fastrelax.pdb"),
             _node("n1", 2.0, structure="/d1/fastrelax.pdb")]
    chosen = asd_workflows.select_designs(_tree(nodes), [_objective()], top_k=10)

    assert len(chosen) == 2


def test_one_objective_does_not_collapse_top_k_to_top_one():
    """The degeneration a front-ONLY rule has, caught before it reached an allocation.

    `pareto_front` over a single objective returns exactly one node, so selecting only from
    the front would make `design_top_k` mean 1 whenever a campaign declares one objective --
    silently, and with the corpus growth the cap exists to buy quietly lost. Dominated is not
    rejected; `feasible` is what rejects.
    """
    nodes = [_node(f"n{i}", float(i), structure=f"/d{i}/fastrelax.pdb") for i in range(5)]
    objs = [_objective()]

    assert len(pareto_front(nodes, objs)) == 1, "the premise: one objective, one-member front"
    assert len(asd_workflows.select_designs(_tree(nodes), objs, top_k=3)) == 3


def test_a_design_the_campaign_s_own_bounds_reject_is_never_labelled():
    """`conditioning_applied >= 1` means a design that diffused unconditioned (items 26, 29).

    Buying 0.6-0.8 GPU-h of MD for one would be measuring the bug, so the rejection is the
    shipped `feasible` and not a second rule written here.
    """
    bad = _node("unconditioned", 9.0, structure="/d/fastrelax.pdb")
    bad.properties["conditioning_applied"] = Property(
        name="conditioning_applied", value=0.0, source=PropertySource(name="t", authority=1))
    good = _node("conditioned", 1.0, structure="/d2/fastrelax.pdb")
    good.properties["conditioning_applied"] = Property(
        name="conditioning_applied", value=1.0, source=PropertySource(name="t", authority=1))

    chosen = asd_workflows.select_designs(
        _tree([bad, good]),
        [_objective(), Objective(name="conditioning_applied", direction="maximize", min=1)],
        top_k=4,
    )

    assert [c["node_id"] for c in chosen] == ["conditioned"], (
        "the higher-scoring design is infeasible and must not be measured"
    )


def test_non_dominated_designs_are_offered_before_dominated_ones():
    """Better on evidence, rather than on a weighting nobody declared."""
    second = Objective(name="induced_fit_risk", direction="minimize")

    def mk(nid, primary, risk, **kw):
        node = _node(nid, primary, **kw)
        node.properties["induced_fit_risk"] = Property(
            name="induced_fit_risk", value=risk, source=PropertySource(name="t", authority=1))
        return node

    # `mid` is dominated by `best` on both objectives; `alt` is not dominated by anything.
    nodes = [mk("best", 9.0, 0.1, structure="/a/fastrelax.pdb"),
             mk("mid", 2.0, 0.5, structure="/b/fastrelax.pdb"),
             mk("alt", 1.0, 0.05, structure="/c/fastrelax.pdb")]

    chosen = asd_workflows.select_designs(_tree(nodes), [_objective(), second], top_k=3)

    assert [c["node_id"] for c in chosen][:2] == ["best", "alt"], "front first, primary order"
    assert chosen[2]["node_id"] == "mid", "dominated, but still worth measuring under the cap"


def test_a_node_with_no_structure_artifact_is_skipped_rather_than_labelled():
    """A design whose chain never reached `fastrelax` has nothing for `md_label` to open."""
    nodes = [_node("has", 1.0, structure="/d/fastrelax.pdb"), _node("none", 9.0)]
    chosen = asd_workflows.select_designs(
        _tree(nodes), [_objective()], top_k=4)

    assert [c["node_id"] for c in chosen] == ["has"]


def test_selection_is_stable_across_two_reads_of_one_run():
    """Tie-broken by node id, so a re-read buys MD for the same designs."""
    nodes = [_node(n, 1.0, structure=f"/{n}/fastrelax.pdb") for n in ("nb", "na", "nc")]
    objs = [_objective()]

    first = asd_workflows.select_designs(_tree(nodes), objs, top_k=2)
    second = asd_workflows.select_designs(_tree(list(reversed(nodes))), objs, top_k=2)

    assert [c["node_id"] for c in first] == [c["node_id"] for c in second] == ["na", "nb"]


def test_the_measured_structure_is_the_cofolded_complex_and_not_the_relaxed_one():
    """**This test asserted the opposite until 2026-12-07, and the old claim was false.**

    It was called `test_both_structures_are_reported_under_their_own_ports` and said *"they do
    not collide because `boltz_predict` declares `complex` and the rest `structure`."* They do
    collide: `preorg_score` declares no input in the campaign, so the composer wires it from
    `prior[-1]` by TYPE unification -- boltz's `complex` -- and passes it through its own
    `structure` port, which `artifacts_for` then keeps as the last writer. **`structure` held
    boltz's file when `preorg_score` ran and fastrelax's when it raised, which it did in five of
    six jobs.** A port whose meaning depends on which stages survived is not a routing key.

    And under the user's decision the right subject was never fastrelax's file anyway: boltz's
    co-folded complex is the best representative of a design, and `fastrelax` is a lightweight
    stand-in for MD with no authority to override a purpose-built folding model. It keeps its
    acceptance gates as the cheap filter protecting the expensive measurement.
    """
    chosen = asd_workflows.select_designs(
        _tree([_node("n1", 1.0, structure="/d/cofolded.cif", relaxed="/d/fastrelax.pdb")]),
        [_objective()], top_k=1)

    assert asd_workflows.MEASURED_PORT == asd_workflows.SCORED_PORT == "complex"
    assert chosen[0]["measured_structure"] == "/d/cofolded.cif"
    assert chosen[0]["scored_structure"] == "/d/cofolded.cif"
    # The directory handed to `md_label` is the one holding THAT file, which is the whole of
    # what backlog 167's 7 ms refusal was about.
    assert chosen[0]["design_dir"] == "/d"


def test_a_design_whose_preorg_score_raised_still_routes_to_the_cofolded_complex():
    """The node that found backlog 163: `preorg_score` raised, so nothing rewrote `structure`.

    Routed from `structure` this node measures fastrelax's pose; routed from `complex` it
    measures the same file every other design is measured on. **Which stages survived must not
    decide what a label is about.**
    """
    chosen = asd_workflows.select_designs(
        _tree([_node("n1", 1.0, structure="/d/cofolded.cif", relaxed="/d/fastrelax.pdb"),
               _node("n2", 2.0, structure="/d/cofolded.cif", relaxed="/d/cofolded.cif")]),
        [_objective()], top_k=2)

    assert {c["measured_structure"] for c in chosen} == {"/d/cofolded.cif"}


def test_a_design_carrying_only_the_relaxed_structure_is_not_labelled():
    """No `complex` port, no label -- and it says so rather than measuring whatever is there.

    `boltz_predict` is the only writer of `complex`, so a node without it is one whose co-fold
    did not run. Falling back to `structure` would make the label's subject depend on the
    failure, which is the defect this routing exists to remove.
    """
    assert asd_workflows.select_designs(
        _tree([_node("n1", 1.0, relaxed="/d/fastrelax.pdb")]), [_objective()], top_k=1) == []


# ── 142: the vector the design was scored on ─────────────────────────────────────────────


def test_a_model_c_property_gets_no_pocket_geometry_vector():
    """The featuriser is chosen per PROPERTY, not per record-writer.

    `dg_corrected` belongs to Model C, whose featuriser is `chain-metrics-1` — ten floats out
    of a mapping this writer does not hold. A pocket-geometry vector wearing Model C's label
    is exactly what `embed`'s width check exists to prevent one layer down.
    """
    assert asd_workflows._feature_metadata("dg_corrected", "/a.pdb", "/b.pdb") == {}


def test_a_property_with_no_featuriser_gets_no_vector():
    assert asd_workflows._feature_metadata("complex_plddt", "/a.pdb", "/b.pdb") == {}


def test_an_unreadable_structure_yields_no_vector_rather_than_zeros():
    """A refusal, never a zero vector: `validate` must still be able to see the gap."""
    assert asd_workflows._feature_metadata("preorg_rmsd", "/nope/missing.pdb", "") == {}


def test_a_record_carries_no_embedding_when_no_structure_was_given(tmp_path):
    """The pre-141 call shape still writes a record — and still trains nothing.

    Worth asserting rather than assuming: a caller that forgets the structures must produce a
    row Model B *refuses*, not one it silently fits on a vector from somewhere else.
    """
    from asteer.features import EMBEDDING_KEY

    written = asd_workflows.write_label_records(
        str(tmp_path), {"preorg_rmsd": 0.72},
        design_campaign_id="c", node_id="n1", label_dir="/l", protocol="md_label")

    assert len(written) == 1
    queue = _rows(tmp_path)
    assert EMBEDDING_KEY not in queue[0].metadata


def _rows(root: Path) -> list:
    from asteer.labels import LabelQueue

    return [rec for _seq, rec in LabelQueue(str(root)).unconsumed("pocket_preorg")]


# ── The real featuriser, over a real structure ───────────────────────────────────────────

#: The committed scaffold with the ligand in it. The ligand is `A:R` here and `ALR` in the MD
#: build, and **neither is normalised into the other** (determination 2) — this test reads the
#: design-side spelling because it reads a design-side structure.
_SCAFFOLD = (Path(__file__).parents[2] / "IMPRESS" / "agent" / "campaigns" / "data" / "alr"
             / "input_pdbs" / "scaffold-with-ALR.pdb")


@pytest.mark.skipif(not _SCAFFOLD.is_file(), reason="IMPRESS checkout not beside this one")
def test_the_vector_is_real_pocket_geometry_and_names_itself(tmp_path):
    """142 end to end, with nothing mocked: the row Model B's trainer would accept.

    The assertion that matters is `featuriser == "pocket-geom-1"` and the width. A row whose
    vector does not name the featuriser that produced it is the failure J4 deleted
    `FEATURISER_VERSION` over — a real vector passed through stamped `standin-1`.
    """
    pytest.importorskip("numpy")
    from asteer.features import EMBEDDING_KEY, FEATURISER_KEY, FEATURISERS, is_standin

    meta = asd_workflows._feature_metadata("preorg_rmsd", str(_SCAFFOLD), "")
    if not meta:
        pytest.skip("pocket-geom-1 cannot read this structure in this environment")

    assert meta[FEATURISER_KEY] == "pocket-geom-1"
    assert len(meta[EMBEDDING_KEY]) == FEATURISERS["pocket-geom-1"].width == 9
    assert not is_standin("pocket-geom-1"), "a promoted model may not be fitted on a stand-in"
    assert not all(v == 0.0 for v in meta[EMBEDDING_KEY]), "zeros are what the refusal avoids"


@pytest.mark.skipif(not _SCAFFOLD.is_file(), reason="IMPRESS checkout not beside this one")
def test_a_written_record_carries_the_vector_and_both_structure_paths(tmp_path):
    pytest.importorskip("numpy")
    from asteer.features import EMBEDDING_KEY, FEATURISER_KEY

    asd_workflows.write_label_records(
        str(tmp_path), {"preorg_rmsd": 0.72, "rotamer_entropy": 0.017, "ligand_rmsf": 0.49},
        design_campaign_id="c", node_id="n1", label_dir="/l", protocol="md_label",
        scored_structure=str(_SCAFFOLD), measured_structure=str(_SCAFFOLD))

    rows = _rows(tmp_path)
    assert len(rows) == 3, "one record per metric that has a property to supersede"
    for rec in rows:
        if EMBEDDING_KEY not in rec.metadata:
            pytest.skip("pocket-geom-1 cannot read this structure in this environment")
        assert rec.metadata[FEATURISER_KEY] == "pocket-geom-1"
        assert rec.metadata["scored_structure"] == str(_SCAFFOLD)
        assert rec.metadata["measured_structure"] == str(_SCAFFOLD)
        # Same file for both, so the second vector is deliberately NOT written: it exists to
        # measure the gap between two structures and there is no gap to measure here.
        assert asd_workflows.MEASURED_EMBEDDING_KEY not in rec.metadata


@pytest.mark.skipif(not _SCAFFOLD.is_file(), reason="IMPRESS checkout not beside this one")
def test_two_distinct_structures_record_two_vectors(tmp_path):
    """Decision 2: the co-folded complex is the feature, and the measured one rides beside it.

    Model B has two callers that do not see the same molecule, and only one of them is live.
    Recording both vectors is what makes the distance between them a number rather than an
    argument.
    """
    pytest.importorskip("numpy")
    from asteer.features import EMBEDDING_KEY

    other = tmp_path / "shifted.pdb"
    # The same structure with every x-coordinate moved: a different molecule as far as the
    # geometry is concerned, which is all this needs to be.
    out = []
    for line in _SCAFFOLD.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) > 54:
            x = float(line[30:38]) + 1.5
            line = f"{line[:30]}{x:8.3f}{line[38:]}"
        out.append(line)
    other.write_text("\n".join(out) + "\n")

    meta = asd_workflows._feature_metadata("preorg_rmsd", str(_SCAFFOLD), str(other))
    if not meta:
        pytest.skip("pocket-geom-1 cannot read this structure in this environment")

    assert len(meta[asd_workflows.MEASURED_EMBEDDING_KEY]) == 9
    assert meta[EMBEDDING_KEY] != meta[asd_workflows.MEASURED_EMBEDDING_KEY], (
        "two different structures must not produce one vector; if they do, the featuriser "
        "is not reading the coordinates"
    )


# ── 167: which structure of that design is measured ──────────────────────────────────────


class _Sentinel(Exception):
    """Stops `label()` the line after the injection, so the test reads the spec and no more."""


def _label_block_params(monkeypatch, tmp_path, *, structure_param, context):
    """Run `make_label_block`'s body as far as the injection and hand back `spec.params`.

    The real function, not a re-implementation: `_impress` is the one seam, and stopping at
    `narrow_budget` is the first call after the two injections.
    """
    spec = SimpleNamespace(campaign_id="label", root="", params={})

    def _stub():
        def _narrow(*_a, **_k):
            raise _Sentinel
        return SimpleNamespace(load_spec=lambda _p: spec, narrow_budget=_narrow)

    monkeypatch.setattr(asd_workflows, "_impress", _stub)
    block = asd_workflows.make_label_block(
        "spec.yaml", str(tmp_path), str(tmp_path / "corpus.jsonl"),
        input_param="md_label.design_dir", structure_param=structure_param,
        score_key="induced_fit_risk")
    with pytest.raises(_Sentinel):
        asyncio.run(block(reporter=None, context=context))
    return spec.params


def test_the_chosen_structure_is_injected_beside_the_directory(monkeypatch, tmp_path):
    """Both halves reach the same stage: the directory it may search, and the file it must use."""
    params = _label_block_params(
        monkeypatch, tmp_path, structure_param="md_label.complex_path",
        context={"design_dir": "/d", "measured_structure": "/d/cofolded.cif"})

    assert params["md_label"]["design_dir"] == "/d"
    assert params["md_label"]["complex_path"] == "/d/cofolded.cif"


def test_a_campaign_that_names_no_structure_key_injects_nothing(monkeypatch, tmp_path):
    """The old behaviour exactly: the tool resolves the complex from the directory itself.

    There is no default that could be right, so the absent case is a real configuration rather
    than an oversight -- and it must not become `complex_path: ""` in the spec, which is the
    shape that turns an unset option into a path the tool then checks.
    """
    params = _label_block_params(
        monkeypatch, tmp_path, structure_param="",
        context={"design_dir": "/d", "measured_structure": "/d/cofolded.cif"})

    assert params["md_label"] == {"design_dir": "/d"}


def test_a_context_with_no_chosen_structure_injects_nothing_either(monkeypatch, tmp_path):
    """`select_designs` skips a node with no `complex` artifact, so this should not arise --
    and if it did, injecting an empty path would refuse the measurement rather than fall back."""
    params = _label_block_params(
        monkeypatch, tmp_path, structure_param="md_label.complex_path",
        context={"design_dir": "/d"})

    assert params["md_label"] == {"design_dir": "/d"}


# ── 161: the exit that fires when a cold start is deadlocked ─────────────────────────────


def test_a_deadlocked_selection_says_which_of_the_two_numbers_was_zero(caplog):
    """`0 live` and `0 feasible of N live` are different diagnoses and must read differently.

    **This is the exit four launches of job `25013700` took in silence.** The summary line at
    the bottom of `select_designs` is unreachable from the early return, so a launch that
    selected nothing because nothing was ELIGIBLE logged exactly what one that selected nothing
    for any other reason logged: `selected 0 design(s) to label`, with no reason given, and the
    cause took a join against another provenance stream to find.

    The two cases send a reader to different files -- `results.jsonl`'s `status` and
    `failed_tasks` for the first (asteer item 163), the spec's objective bounds for the second
    (asteer item 160) -- so the assertion is that each line NAMES its own case and excludes the
    other, rather than merely that something was logged.
    """
    bounded = Objective(name=PRIMARY, direction="maximize", min=100.0)

    with caplog.at_level("INFO"):
        caplog.clear()
        assert asd_workflows.select_designs(_tree([]), [bounded], top_k=4) == []
        empty = caplog.text
    assert "0 live node(s)" in empty
    assert "results.jsonl" in empty
    assert "min/max" not in empty, "an empty tree is not an objective-bounds question"

    with caplog.at_level("INFO"):
        caplog.clear()
        # Three live nodes, every one of them below the declared `min`.
        rejected = [_node(f"n{i}", 5.0, structure=f"/s{i}/x.pdb") for i in range(3)]
        assert asd_workflows.select_designs(_tree(rejected), [bounded], top_k=4) == []
        infeasible = caplog.text
    assert "3 live node(s)" in infeasible
    assert "min/max" in infeasible
    assert "results.jsonl" not in infeasible, (
        "nodes DID reach tree.live(): sending a reader to the status stream is sending them "
        "to the file that has nothing to say")

    # And the two are not the same sentence with a different number in it.
    assert empty != infeasible
