"""E2 — three resident surrogate workflows, and the controller asks for the rounds.

**The claim worth a reviewer's time is a negative one:** nothing starts a training round except
the controller. ROME's `TrainerConfig.auto_train` defaults to `True` and its polling loop then
fires a round the moment a corpus crosses `min_samples` — which makes "do the surrogates need
updating" a sample count, and that question belongs to the reasoner (backlog 127, option 3, and
the D1/D3 decisions behind it). So `test_auto_train_is_off_on_every_surrogate` reads the flag off
the constructed `TrainerConfig` rather than inferring it from a round that did not happen.

The second is that these workflows are **resident**: launched once, holding a slot, ending with
the campaign. `test_the_spec_declares_them_resident` is about `launch_on_start` and the absence
of a wall-time bound, because a bound there would cancel the stream the design chain is scoring
against.

Nothing here needs Dragon or a GPU. `build_surrogate` constructs on a laptop — `rome.Manager`
takes the engine by injection and starts nothing — which is what makes the flag assertable.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.aucam import PolicyResult

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
if str(ASD) not in sys.path:
    sys.path.insert(0, str(ASD))

import workflows as asd_workflows  # noqa: E402
from controller import AsdController, AsdPolicy  # noqa: E402

#: An `md_label` spec `impress_a.load_spec` accepts, copied from `test_steering_seam.py` --
#: it needs `goal`, a backend and a budget, which a hand-minimised one does not have.
LABEL_SPEC = """
campaign_id: labels-md-under-e2
goal: "Measure preorganisation"
backend: concurrent
backend_config: {workers: 1}
max_cycles: 1
site: {gpu_api: cuda, gpus_per_node: 1}
budget: {gpu_hours: 96.0, cpu_hours: 64.0}
stages: [md_label]
objectives:
  - {name: preorg_rmsd,     direction: minimize}
  - {name: rotamer_entropy, direction: minimize}
  - {name: ligand_rmsf,     direction: minimize}
"""

ROME = Path(__file__).resolve().parents[2] / "ROME"
EXAMPLE = ROME / "examples" / "impress" / "small_molecule_binding"
needs_rome = pytest.mark.skipif(
    not EXAMPLE.is_dir(), reason="the ROME checkout is not beside this repo")


def _settings(tmp_path: Path, model_id: str, asd):
    return asd.Settings(
        output_dir=str(tmp_path),
        label_root=str(tmp_path / "labels"),
        registry_root=str(tmp_path / "registry"),
        checkpoint_root=str(tmp_path / "ckpt"),
        min_samples={model_id: 20},
        trainer_gpus={model_id: 1},
    )


# ---------------------------------------------------------------------------
# the naming rule, and the copy that has to stay honest
# ---------------------------------------------------------------------------


def test_the_workflow_name_is_one_rule_and_not_a_table():
    assert asd_workflows.surrogate_workflow("pocket_preorg") == "surrogate_pocket_preorg"
    assert all(
        asd_workflows.surrogate_workflow(m).endswith(m) for m in asd_workflows.SURROGATE_MODELS
    )


def test_the_model_list_agrees_with_the_gate_that_judges_them():
    """`SURROGATE_MODELS` is a copy of `asteer.promotion.PROPERTIES_FOR_MODEL`'s keys, because
    `asteer` may not be imported at `workflows.py`'s module scope. A copy is only honest while
    something compares it, and this is that something."""
    promotion = pytest.importorskip("asteer.promotion")
    assert set(asd_workflows.SURROGATE_MODELS) == set(promotion.PROPERTIES_FOR_MODEL)


# ---------------------------------------------------------------------------
# auto_train, which is the whole episode
# ---------------------------------------------------------------------------


@needs_rome
def test_auto_train_is_off_on_every_surrogate(tmp_path):
    """Read off the constructed config, not inferred from a round not happening.

    ROME's default is `True` (`rome/trainer.py:181`) and the retired `_rome_round` set it
    `False` with the reason in the file: *"The controller decides when to train. Left on, ROME
    would start a round on its own as soon as the corpus crossed `min_samples`."*
    """
    asd_workflows.rome_example_dir(str(ROME))
    import run_asd_surrogates_rome as asd

    for model_id in asd_workflows.SURROGATE_MODELS:
        s = asd.build_surrogate(
            object(), _settings(tmp_path, model_id, asd), model_id, auto_train=False)
        assert s.manager.trainer.config.auto_train is False, model_id


@needs_rome
def test_the_standalone_runner_keeps_romes_default(tmp_path):
    """`build_surrogate` has no `auto_train` default of its own, and that asymmetry is the
    point: the Phase II runner has no controller, so a polling loop is the only thing that
    could start a round there."""
    asd_workflows.rome_example_dir(str(ROME))
    import run_asd_surrogates_rome as asd

    s = asd.build_surrogate(object(), _settings(tmp_path, "pocket_preorg", asd), "pocket_preorg")
    assert s.manager.trainer.config.auto_train is True


@needs_rome
def test_one_model_needs_settings_for_one_model(tmp_path):
    """What writing this test found. `_trainers` built all three and each indexed
    `trainer_gpus[model_id]`, so bringing up ONE surrogate raised `KeyError` on the other two —
    the extraction looked like it cost two spare objects and it also demanded two spare
    settings entries."""
    asd_workflows.rome_example_dir(str(ROME))
    import run_asd_surrogates_rome as asd

    settings = _settings(tmp_path, "pocket_preorg", asd)   # ONE key in each dict
    assert sorted(asd._trainers(settings, only="pocket_preorg")) == ["pocket_preorg"]
    with pytest.raises(KeyError):
        asd._trainers(settings)          # all three, and two have no gpu count
    with pytest.raises(KeyError, match="not one of the three"):
        asd._trainers(settings, only="ligandmpnn")


# ---------------------------------------------------------------------------
# the controller asking
# ---------------------------------------------------------------------------


def _asked(ctrl) -> list[tuple[str, str]]:
    res = PolicyResult()
    ctrl._request_rounds(res)
    return [(m.to, m.name) for m in res.messages]


def test_a_round_is_asked_for_only_once_the_labels_are_there():
    ctrl = AsdController(AsdPolicy(surrogates=("pocket_preorg",), min_labels_per_round=8))
    ctrl.labels_written = 7
    assert _asked(ctrl) == []
    ctrl.labels_written = 8
    assert _asked(ctrl) == [("surrogate_pocket_preorg", "train")]


def test_the_same_labels_do_not_buy_a_second_round():
    """`_rounds_asked_at` is what stops a model being asked again on the next cycle for labels
    it has already been given."""
    ctrl = AsdController(AsdPolicy(surrogates=("pocket_preorg",), min_labels_per_round=4))
    ctrl.labels_written = 5
    assert len(_asked(ctrl)) == 1
    assert _asked(ctrl) == [], "asked twice for the same five labels"
    ctrl.labels_written = 9
    assert len(_asked(ctrl)) == 1, "four more labels is another round"


def test_each_model_is_asked_on_its_own_workflow():
    ctrl = AsdController(AsdPolicy(min_labels_per_round=2))
    ctrl.labels_written = 10
    assert sorted(_asked(ctrl)) == [
        ("surrogate_aff_delta", "train"),
        ("surrogate_lig_anchor", "train"),
        ("surrogate_pocket_preorg", "train"),
    ]


def test_the_train_message_is_not_sticky():
    """A round is an EVENT. A sticky `train` would be replayed to the workflow AuCaM relaunches
    after a restart and fire a round nobody asked for; the promotion message is sticky because
    it is a STATE."""
    ctrl = AsdController(AsdPolicy(surrogates=("pocket_preorg",), min_labels_per_round=1))
    ctrl.labels_written = 3
    res = PolicyResult()
    ctrl._request_rounds(res)
    assert res.messages and all(m.sticky is False for m in res.messages)
    assert res.messages[0].payload["model_id"] == "pocket_preorg"


def test_zero_disables_asking_and_therefore_training():
    ctrl = AsdController(AsdPolicy(min_labels_per_round=0))
    ctrl.labels_written = 1000
    assert _asked(ctrl) == []


def test_asking_happens_in_decide_beside_the_promotion_hook():
    """Over the decision rather than the method: a `_request_rounds` nothing calls is a round
    nobody asks for, and with `auto_train=False` that means nothing ever trains."""
    ctrl = AsdController(AsdPolicy(surrogates=("pocket_preorg",), min_labels_per_round=1,
                                   design_in_flight=0))
    ctrl.labels_written = 4
    res = ctrl.decide({"running": {}, "queue_snapshot": None})
    assert [(m.to, m.name) for m in res.messages] == [("surrogate_pocket_preorg", "train")]


# ---------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------


def _build_spec(tmp_path: Path, **over):
    mod_spec = importlib.util.spec_from_file_location(
        "asd_run_campaign_e2", ASD / "run_campaign.py")
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_spec.name] = mod
    mod_spec.loader.exec_module(mod)
    label_spec = tmp_path / "labels.yaml"
    label_spec.write_text(LABEL_SPEC)
    cfg = {
        "label_input_param": "md_label.design_dir",
        "score_key": "preorg_rmsd",
        "promotion": {"model_id": "pocket_preorg"},
        "capacity": {"cpus": 4},
        "spending": {"cpu_hours": 1.0},
        **over,
    }
    args = argparse.Namespace(
        name="e2", design_spec=str(tmp_path / "design.yaml"), label_spec=str(label_spec),
        run_root=str(tmp_path / "runs"), corpus=str(tmp_path / "corpus"),
        checkpoints=str(tmp_path / "ckpt"), checkpoint_dir=None,
        label_store=str(tmp_path / "labels"), surrogates="", model="D", no_guard=True,
    )
    pytest.importorskip("impress_a")
    return mod.build_spec(cfg, args)


def test_the_spec_declares_one_workflow_per_surrogate(tmp_path):
    built = _build_spec(tmp_path)
    names = sorted(w.name for w in built.workflows)
    assert names == [
        "design", "label",
        "surrogate_aff_delta", "surrogate_lig_anchor", "surrogate_pocket_preorg",
    ]


def test_the_spec_declares_them_resident(tmp_path):
    """Launched once and ended by the campaign. A `max_wall_time_s` here would cancel the
    stream the design chain is scoring against."""
    built = _build_spec(tmp_path)
    for wf in built.workflows:
        resident = wf.name.startswith("surrogate_")
        assert wf.launch_on_start is resident, wf.name
        if resident:
            assert wf.max_wall_time_s is None, wf.name


def test_three_resident_types_need_more_than_four_concurrent_workflows(tmp_path):
    """Three slots held for the whole campaign, so at AuCaM's old 4 the design and label
    workflows would contend for the one left. D3's 28 spare slots are asyncflow's TASK
    admission; this is AuCaM's WORKFLOW admission, a different level and a different unit."""
    built = _build_spec(tmp_path, max_concurrent_workflows=8)
    assert built.budget.max_concurrent_workflows == 8
    resident = [w for w in built.workflows if w.launch_on_start]
    assert len(resident) == 3
    assert built.budget.max_concurrent_workflows > len(resident) + 1


def test_a_model_this_project_does_not_train_is_refused(tmp_path):
    """D1: the three surrogates and nothing else. `ligandmpnn` stays a stage called at fixed
    weights, and an unsteered control arm is only a control if the generator is held still."""
    with pytest.raises(ValueError, match="not models this project trains"):
        _build_spec(tmp_path, surrogates={"models": ["ligandmpnn"]})


def test_the_controller_may_promote_exactly_the_models_that_have_a_workflow(tmp_path):
    built = _build_spec(tmp_path, surrogates={"models": ["pocket_preorg"]})
    assert built.controller.p.surrogates == ("pocket_preorg",)
    assert [w.name for w in built.workflows if w.launch_on_start] == ["surrogate_pocket_preorg"]


# ---------------------------------------------------------------------------
# finding the example
# ---------------------------------------------------------------------------


@needs_rome
def test_the_example_is_found_and_put_on_the_path():
    """ROME's `pyproject.toml` has `include = ["rome*"]`, so an editable install exposes `rome`
    and not `examples.impress.*`. `asteer/tests/m1/real_substrate.py` solved it first."""
    found = asd_workflows.rome_example_dir(str(ROME))
    assert Path(found) == EXAMPLE
    assert found in sys.path and str(ROME) in sys.path


def test_a_missing_checkout_names_the_directories_it_looked_in(tmp_path, monkeypatch):
    monkeypatch.delenv("ASD_ROME_ROOT", raising=False)
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    monkeypatch.setattr(asd_workflows, "__file__", str(tmp_path / "a" / "b" / "c" / "w.py"))
    with pytest.raises(FileNotFoundError, match="set \\$ASD_ROME_ROOT"):
        asd_workflows.rome_example_dir(str(tmp_path / "nowhere"))


# ---------------------------------------------------------------------------
# the resident loop itself
# ---------------------------------------------------------------------------
#
# Driven against a stub `run_asd_surrogates_rome`, which is the only way to exercise the loop
# without Dragon: `manager.start()` and `start_training` are what need an allocation, and the
# loop's own behaviour -- it reports repeatedly, it trains only when asked, it stops its manager
# when cancelled -- is what this episode wrote. `build_surrogate`'s real construction is
# asserted above; this is the body around it.


class _FakeManager:
    def __init__(self, status: list[str] | None = None) -> None:
        self.started = self.stopped = 0
        self.rounds = 0
        self.data = SimpleNamespace(total_count=0)
        self.trainer = SimpleNamespace(rounds_completed=0, config=SimpleNamespace(auto_train=None))
        #: The handle the block publishes to the design client (asteer item 149). A sentinel
        #: rather than a stream: what is asserted is that THIS object reaches `bind_stream`,
        #: because the defect was that no object reached it at all.
        self.stream = SimpleNamespace(name="rome-stream")
        self.status = list(status or ["RUNNING"])

    def report(self) -> dict:
        """ROME's own health, in the shape `Stream.report` returns it (asteer item 148)."""
        return {"streams": {"pocket_preorg": {
            "kind": "inference", "status": list(self.status),
            "tasks": 1, "pending": 0, "model_version": self.rounds}}}

    async def start(self) -> None:
        self.started += 1

    async def stop(self) -> None:
        self.stopped += 1

    async def start_training(self, force: bool = False) -> str:
        self.rounds += 1
        self.trainer.rounds_completed = self.rounds
        return f"/ckpt/v{self.rounds}"


class _FakeReporter:
    """`emit` and `messages`, which is all a non-IMPRESS block uses of `WorkflowReporter`."""

    def __init__(self, inbox: list | None = None) -> None:
        self.emitted: list[dict] = []
        self.inbox = list(inbox or [])

    async def emit(self, score: float = 0.0, metrics: dict | None = None) -> None:
        self.emitted.append(dict(metrics or {}))

    async def messages(self) -> list:
        out, self.inbox = self.inbox, []
        return out


class _FakeRomeSurrogateStream:
    """`RomeSurrogateStream` as far as the block is concerned: built from the manager's own
    stream and handed straight to `bind_stream`. The real class needs a live `rome.Stream`.

    `score` raises rather than returning: the block must never call it. `RomeSurrogateStream`
    is synchronous and "must never be called on the event loop that drives the stream"
    (`streams.py:234-252`); `preorg_score` calls it from a `local` pool thread instead.
    """

    def __init__(self, stream, model_id, *, timeout=30.0):
        self.stream, self.model_id, self.timeout = stream, model_id, float(timeout)

    def score(self, request):
        raise AssertionError("the surrogate block must not score on the stream's own loop")


def _stub_rome(monkeypatch, manager, *, owed=0, added=0, auto_train_seen=None):
    """A stand-in for ROME's example module, recording what `build_surrogate` was asked for.

    `streams` is stubbed beside it because the block imports it by bare name out of the
    example directory, and `rome_example_dir` is stubbed here -- so whether the real module
    were importable would depend on which test ran first. `impress_a` is NOT stubbed: the
    binding API is the thing under test, and a stub that accepts anything would pass a
    signature change straight through.
    """
    pytest.importorskip("impress_a.tools.asteer_design_agents")
    monkeypatch.setitem(sys.modules, "streams",
                        SimpleNamespace(RomeSurrogateStream=_FakeRomeSurrogateStream))
    surrogate = SimpleNamespace(
        model_id="pocket_preorg", manager=manager,
        recorder=SimpleNamespace(version=3, artifact=""), corpus=None)

    def build_surrogate(flow, settings, model_id, *, auto_train=None):
        if auto_train_seen is not None:
            auto_train_seen.append(auto_train)
        manager.trainer.config.auto_train = auto_train
        return surrogate

    stub = SimpleNamespace(
        Settings=lambda **kw: SimpleNamespace(**kw),
        build_surrogate=build_surrogate,
        pump=lambda s: {"model_id": s.model_id, "owed": owed, "added": added},
    )
    monkeypatch.setitem(sys.modules, "run_asd_surrogates_rome", stub)
    monkeypatch.setattr(asd_workflows, "rome_example_dir", lambda root=None: "/stub")
    return stub


def _block(tmp_path: Path, **over):
    kw = {
        "label_store": str(tmp_path / "labels"),
        "registry_root": str(tmp_path / "registry"),
        "checkpoint_root": str(tmp_path / "ckpt"),
        "output_dir": str(tmp_path),
        "poll_interval_s": 0.01,
        **over,
    }
    return asd_workflows.make_surrogate_block("pocket_preorg", **kw)


async def _run_until(block, reporter, *, reports: int, timeout: float = 5.0):
    """Start the resident block, wait for `reports` reports, then cancel it as AuCaM would."""
    task = asyncio.create_task(block(reporter))
    waited = 0.0
    while len(reporter.emitted) < reports and waited < timeout:
        await asyncio.sleep(0.01)
        waited += 0.01
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    return task


def test_the_block_is_resident_and_reports_until_cancelled(tmp_path, monkeypatch):
    """Criterion 1. One launch, many reports, and it never returns on its own: a surrogate that
    finished would take its stream with it, and the design chain is scoring against that."""
    manager = _FakeManager()
    _stub_rome(monkeypatch, manager)
    reporter = _FakeReporter()
    asyncio.run(_run_until(_block(tmp_path), reporter, reports=3))

    assert len(reporter.emitted) >= 3
    assert manager.started == 1, "one launch, not one per report"
    assert {r["model_id"] for r in reporter.emitted} == {"pocket_preorg"}
    assert reporter.emitted[0]["workflow"] == "surrogate_pocket_preorg"
    assert reporter.emitted[0]["published_version"] == 3


def test_the_block_publishes_the_managers_own_stream_and_releases_it(tmp_path, monkeypatch):
    """asteer item 149, as the loop actually runs it rather than as the file reads.

    Job `24974004` aborted on `StreamUnavailable: no stream bound for model 'pocket_preorg'`
    while ROME's log said the stream had started: both halves existed and nothing a campaign
    ran connected them. The release matters as much as the bind -- a binding that outlives
    its stream turns a refusal into a 120-second timeout, which is the worse failure.
    """
    design_client = pytest.importorskip("impress_a.tools.asteer_design_agents")
    manager = _FakeManager()
    _stub_rome(monkeypatch, manager)
    calls: list[tuple] = []
    real_bind, real_unbind = design_client.bind_stream, design_client.unbind_stream

    def bind(model_id, stream):
        calls.append(("bind", model_id, stream))
        return real_bind(model_id, stream)

    def unbind(model_id):
        calls.append(("unbind", model_id))
        return real_unbind(model_id)

    monkeypatch.setattr(design_client, "bind_stream", bind)
    monkeypatch.setattr(design_client, "unbind_stream", unbind)
    design_client.unbind_stream("pocket_preorg")
    calls.clear()

    asyncio.run(_run_until(_block(tmp_path), _FakeReporter(), reports=2))

    kinds = [c[0] for c in calls]
    assert kinds[0] == "bind" and "unbind" in kinds, (
        f"the block bound and released in the order {kinds}")
    _, model_id, stream = calls[0]
    assert model_id == "pocket_preorg"
    assert stream.stream is manager.stream, "bound something other than ROME's live stream"
    assert stream.timeout > 30.0, (
        "the client would give up before `preorg_score`'s declared walltime_s of 120")
    with pytest.raises(design_client.StreamUnavailable):
        design_client.stream_for("pocket_preorg")


def test_a_stream_that_is_not_running_is_loud_in_the_log(tmp_path, monkeypatch, caplog):
    """asteer item 148 -- diagnosis, not a fix. Its cause is still unknown.

    In `24974004` ROME emitted two lines in twenty minutes and nothing at all when the stream
    task went to FAILED six seconds in. `status` is the field that would have named it.
    """
    pytest.importorskip("impress_a.tools.asteer_design_agents")
    manager = _FakeManager(status=["FAILED"])
    _stub_rome(monkeypatch, manager)
    with caplog.at_level("INFO"):
        asyncio.run(_run_until(_block(tmp_path), _FakeReporter(), reports=2))

    lines = [r.getMessage() for r in caplog.records if "stream status" in r.getMessage()]
    assert lines, "a run that says nothing about its stream cannot diagnose item 148"
    assert "FAILED" in lines[0]
    assert any(r.levelname == "ERROR" for r in caplog.records
               if "stream status" in r.getMessage()), "a sick stream logged at INFO is a silence"


def test_no_round_fires_without_being_asked(tmp_path, monkeypatch):
    """Criterion 3, and the episode's whole point. The corpus can be as deep as it likes."""
    manager = _FakeManager()
    manager.data.total_count = 500
    _stub_rome(monkeypatch, manager, owed=40, added=40)
    reporter = _FakeReporter()
    asyncio.run(_run_until(_block(tmp_path), reporter, reports=4))

    assert manager.rounds == 0, "a round fired that nobody asked for"
    assert all(r["rounds_completed"] == 0 for r in reporter.emitted)


def test_the_block_passes_auto_train_false(tmp_path, monkeypatch):
    seen: list = []
    _stub_rome(monkeypatch, _FakeManager(), auto_train_seen=seen)
    asyncio.run(_run_until(_block(tmp_path), _FakeReporter(), reports=1))
    assert seen == [False]


def test_a_train_message_fires_exactly_one_round(tmp_path, monkeypatch):
    """Criterion 4. And two messages arriving before the loop acts are ONE round: a reasoner
    that asks twice in a cycle wants a round, not two."""
    manager = _FakeManager()
    _stub_rome(monkeypatch, manager)
    reporter = _FakeReporter(inbox=[
        SimpleNamespace(name="train", payload={}, seq=1),
        SimpleNamespace(name="train", payload={}, seq=2),
    ])
    asyncio.run(_run_until(_block(tmp_path), reporter, reports=3))
    assert manager.rounds == 1, f"{manager.rounds} round(s) for two messages in one cycle"
    assert reporter.emitted[-1]["rounds_completed"] == 1


def test_a_message_that_is_not_train_starts_nothing(tmp_path, monkeypatch):
    manager = _FakeManager()
    _stub_rome(monkeypatch, manager)
    reporter = _FakeReporter(inbox=[SimpleNamespace(name="model.pocket_preorg", payload={})])
    asyncio.run(_run_until(_block(tmp_path), reporter, reports=2))
    assert manager.rounds == 0


def test_cancellation_stops_the_manager(tmp_path, monkeypatch):
    """Criterion 6. Caught only so the `finally` runs, then re-raised: a resident workflow that
    swallowed `CancelledError` would hold its slot through shutdown."""
    manager = _FakeManager()
    _stub_rome(monkeypatch, manager)
    asyncio.run(_run_until(_block(tmp_path), _FakeReporter(), reports=2))
    assert manager.stopped == 1


def test_a_surrogate_with_no_labels_reports_idle_and_does_not_raise(tmp_path, monkeypatch):
    """Criterion 9. `abfe_label` is unimplemented and `dg_corrected` is what A and C regress on
    (asteer backlog 132), so two of the three pump nothing every cycle. That is the state, and
    the honest thing is to report it."""
    manager = _FakeManager()
    _stub_rome(monkeypatch, manager, owed=0, added=0)
    reporter = _FakeReporter()
    asyncio.run(_run_until(_block(tmp_path), reporter, reports=3))
    assert all(r["owed"] == 0 and r["added"] == 0 for r in reporter.emitted)
    assert manager.rounds == 0 and manager.stopped == 1


def test_a_round_that_overruns_is_reported_rather_than_waited_on(tmp_path, monkeypatch):
    """`_rome_round`'s lesson: in M2 (job 24534359) a round never completed and the campaign sat
    on it to the 4-hour wall, spending 16 GPU-hours on about two seconds of work, with nothing
    logged. The bound turns that into a reported failure."""
    manager = _FakeManager()

    async def never(force: bool = False):
        await asyncio.sleep(60)

    manager.start_training = never
    _stub_rome(monkeypatch, manager)
    reporter = _FakeReporter(inbox=[SimpleNamespace(name="train", payload={})])
    asyncio.run(_run_until(_block(tmp_path, round_timeout_s=0.05), reporter, reports=2))
    assert any(r["round_timeout"] for r in reporter.emitted)


# ---------------------------------------------------------------------------
# a health poll that hangs must not take the campaign with it
# ---------------------------------------------------------------------------
#
# asteer item 166.  On 2026-12-07 (job 25077309) `manager.report()` stopped
# returning inside this loop -- a Dragon ddict key scan over a sub-namespace the
# stream task pops from.  Every coroutine that logs or reaps is on that loop, so
# the campaign went quiet for 31 minutes with no error and no shutdown line, and
# a finished `md_label.json` was never reaped: the round was missed by one label
# that was on disk.  ROME no longer scans, but why that scan never returned is
# NOT established, so the call is bounded.  This is that run as a unit test.


class _HangingManager(_FakeManager):
    """A manager whose health call never returns, as ROME's did on 2026-12-07."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()   # never set by the test, as nothing set it there

    def report(self) -> dict:
        self.entered.set()
        self.release.wait()                # blocks its thread forever
        return super().report()


def test_a_health_poll_that_never_returns_does_not_stop_the_campaign(
        tmp_path, monkeypatch, caplog):
    """THE PROPERTY IS THAT THE LOOP KEEPS GOING, not that the poll succeeds.

    Remove the bound in `probe_off_loop` and this test hangs rather than fails,
    which is exactly what the campaign did for 31 minutes of a one-hour
    allocation.
    """
    manager = _HangingManager()
    _stub_rome(monkeypatch, manager, owed=2, added=2)
    reporter = _FakeReporter()
    caplog.set_level(logging.ERROR)

    asyncio.run(_run_until(_block(tmp_path, stream_probe_timeout_s=0.05),
                           reporter, reports=3, timeout=10.0))

    assert manager.entered.is_set(), "the poll was never made at all"
    assert len(reporter.emitted) >= 3, "the loop stopped when the poll did"
    # Still doing its real work -- reaping labels is what the silence cost.
    assert reporter.emitted[-1]["owed"] == 2
    assert any("the loop was NOT held" in r.message for r in caplog.records), \
        "a bounded hang must say so, or it is another silence"
    manager.release.set()


def test_the_probe_pool_is_not_the_shared_default(tmp_path, monkeypatch):
    """One dedicated worker, because a stranded one in the default pool brings the
    silence back about twenty minutes later looking identical."""
    pool = asd_workflows._probe_pool()
    assert pool is asd_workflows._probe_pool(), "one pool per process"
    assert pool._max_workers == 1
