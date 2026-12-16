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
import yaml

from aucam import PolicyResult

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
    assert asd_workflows.round_workflow("pocket_preorg") == "train_pocket_preorg"
    assert all(
        asd_workflows.round_workflow(m).endswith(m) for m in asd_workflows.SURROGATE_MODELS
    )


def test_there_is_no_surrogate_workflow_left_to_name(tmp_path):
    """asteer item 175, as a name rather than as a number.

    A `surrogate_*` workflow was RESIDENT, and a resident workflow is charged its resources
    times its wall: `{cpus: 8}` against `{cpu_hours: 4.0}` cancelled Model B's stream at
    exactly thirty minutes in job `25094107`. Asserted on the NAME because that is what a
    later reader greps for, and because a config that brought one back would otherwise be
    caught only by a four-hour allocation.
    """
    assert not hasattr(asd_workflows, "surrogate_workflow")
    assert not hasattr(asd_workflows, "make_surrogate_block")
    for name in ("campaign.yaml", "campaign_shakedown.yaml"):
        cfg = yaml.safe_load((ASD / "campaign_configs" / name).read_text())
        declared = sorted(cfg["workflows"])
        assert not [w for w in declared if w.startswith("surrogate_")], name
        assert [w for w in declared if w.startswith("train_")], name


def test_the_model_list_agrees_with_the_gate_that_judges_them():
    """`SURROGATE_MODELS` is a copy of `asteer.promotion.PROPERTIES_FOR_MODEL`'s keys, because
    `asteer` may not be imported at `workflows.py`'s module scope. A copy is only honest while
    something compares it, and this is that something."""
    promotion = pytest.importorskip("asteer.promotion")
    # **The relation changed with R2b and the comparison still has to hold** (S1b). The gate
    # judges SERVED ids, and a model that trains once is now served under one id per property,
    # so equality with the trained list stopped being the right statement. What must be true is
    # that the gate can judge everything this project serves -- the direction that matters,
    # because an id nobody can judge is a cold start that fails at the gate instead of here.
    served = {sid for m in asd_workflows.SURROGATE_MODELS
              for sid in promotion.promotable_ids(m)}
    assert served <= set(promotion.PROPERTIES_FOR_MODEL), (
        f"served but unjudgeable: {sorted(served - set(promotion.PROPERTIES_FOR_MODEL))}")
    # And every TRAINED id is still declared, which is what the copy was for.
    assert set(asd_workflows.SURROGATE_MODELS) <= set(promotion.PROPERTIES_FOR_MODEL)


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


def _asked(ctrl) -> list[str]:
    """The round workflows one pass asks for.

    ~~`(m.to, m.name)` over `res.messages`~~ -- A ROUND IS A LAUNCH SINCE asteer item 175.
    There is no resident workflow left to address a message to, and a round is a unit of work
    with a cost, which is what AuCaM schedules.
    """
    res = PolicyResult()
    ctrl._request_rounds(res)
    return [r.workflow_type for r in res.launch_requests]


def test_a_round_is_asked_for_only_once_the_labels_are_there():
    ctrl = AsdController(AsdPolicy(surrogates=("pocket_preorg",), min_labels_per_round=8))
    ctrl.labels_written = 7
    assert _asked(ctrl) == []
    ctrl.labels_written = 8
    assert _asked(ctrl) == ["train_pocket_preorg"]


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
        "train_aff_delta", "train_lig_anchor", "train_pocket_preorg",
    ]


def test_a_round_is_asked_for_as_a_launch_and_not_as_a_message():
    """~~A round is an EVENT, so a sticky `train` would be replayed after a restart~~ -- a
    round is a LAUNCH, and happens once by being made (asteer item 175). The promotion message
    is still a message because it is a STATE, which is why this asserts BOTH halves: the round
    left `messages` and the promotion did not."""
    ctrl = AsdController(AsdPolicy(surrogates=("pocket_preorg",), min_labels_per_round=1))
    ctrl.labels_written = 3
    res = PolicyResult()
    ctrl._request_rounds(res)
    assert res.messages == [], "a round that is still a message addresses a workflow that is "\
                               "no longer resident"
    assert [r.workflow_type for r in res.launch_requests] == ["train_pocket_preorg"]
    assert res.launch_requests[0].context["model_id"] == "pocket_preorg"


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
    assert [r.workflow_type for r in res.launch_requests] == ["train_pocket_preorg"]


# ---------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------


def _campaign_module():
    """`run_campaign` loaded under its own name, so a test may reach its helpers too."""
    mod_spec = importlib.util.spec_from_file_location(
        "asd_run_campaign_e2", ASD / "run_campaign.py")
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_spec.name] = mod
    mod_spec.loader.exec_module(mod)
    return mod


def _build_spec(tmp_path: Path, service=None, **over):
    mod = _campaign_module()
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
    return mod.build_spec(cfg, args, service)


def test_the_spec_declares_one_round_workflow_per_surrogate(tmp_path):
    built = _build_spec(tmp_path)
    names = sorted(w.name for w in built.workflows)
    assert names == [
        "design", "label", "train_aff_delta", "train_lig_anchor", "train_pocket_preorg",
    ]


def test_nothing_this_campaign_declares_is_resident_any_more(tmp_path):
    """THE TEST THAT IS asteer item 175.

    ~~Launched once and ended by the campaign. A `max_wall_time_s` here would cancel the
    stream the design chain is scoring against.~~ -- that sentence was true, and the
    `spending_limit` was the same bound by another road: 8 cpus x 0.5 h against 4.0
    `cpu_hours` auto-cancelled the stream at 30 m 03 s in job `25094107`, after which six
    design launches failed because every round on this arm ends in `preorg_score`.

    So every workflow this campaign declares now has a wall AND is launched by the controller
    with a reason, and serving the model is `SurrogateService`, which the driver owns. Asserted
    over EVERY workflow rather than over the round ones, because the defect was a workflow that
    was allowed to have no wall at all -- in the built spec for the launch, and in the SHIPPED
    configs for the wall, since the wall is a declared number and the fixture declares none.
    """
    built = _build_spec(tmp_path)
    for wf in built.workflows:
        assert wf.launch_on_start is False, wf.name
    for name in ("campaign.yaml", "campaign_shakedown.yaml"):
        cfg = yaml.safe_load((ASD / "campaign_configs" / name).read_text())
        for wf_name, wf in cfg["workflows"].items():
            assert wf.get("max_wall_time_s"), f"{name}:{wf_name} has no wall, which is what a "\
                                              "service is"


def test_a_rounds_limit_clears_the_wall_its_own_body_bounds_it_by(tmp_path):
    """The derivation, checked rather than restated: a round is bounded at `round_timeout_s`
    inside its body, so the most it can hold is that wall times the resources it declares, and
    the limit must clear it or AuCaM cancels a round that was behaving.

    **Not backlog 138's factor of ten**, and the reason is checkable: that rule is about
    `narrow_budget`, whose two call sites are both IMPRESS campaigns. A ROME round admits no
    IMPRESS pattern, so there is no 10 % interlock to clear -- the margin here is the 25 %
    AuCaM itself applies to a type after a cancel.
    """
    cfg = yaml.safe_load((ASD / "campaign_configs" / "campaign.yaml").read_text())
    bound_h = float((cfg.get("surrogates") or {}).get("round_timeout_s", 1800.0)) / 3600.0
    for name, wf in cfg["workflows"].items():
        if not name.startswith("train_"):
            continue
        res, limit = wf.get("resources") or {}, wf.get("spending_limit") or {}
        for unit, held in (("cpu_hours", res.get("cpus", 0)), ("gpu_hours", res.get("gpus", 0))):
            if not held:
                continue
            assert limit.get(unit, 0) >= held * bound_h, f"{name}.{unit}"
        assert wf["max_wall_time_s"] >= bound_h * 3600.0, name


def test_a_model_this_project_does_not_train_is_refused(tmp_path):
    """D1: the three surrogates and nothing else. `ligandmpnn` stays a stage called at fixed
    weights, and an unsteered control arm is only a control if the generator is held still."""
    with pytest.raises(ValueError, match="not models this project trains"):
        _build_spec(tmp_path, surrogates={"models": ["ligandmpnn"]})


def test_the_controller_may_promote_exactly_the_models_that_have_a_workflow(tmp_path):
    built = _build_spec(tmp_path, surrogates={"models": ["pocket_preorg"]})
    assert built.controller.p.surrogates == ("pocket_preorg",)
    assert [w.name for w in built.workflows if w.name.startswith("train_")] == [
        "train_pocket_preorg"]


def test_the_models_with_a_round_are_the_models_the_service_serves(tmp_path):
    """One reading of `surrogates:`, not two. A model with a round and no stream trains
    something nothing serves; a stream with no round serves something nothing retrains."""
    mod = _campaign_module()
    args = argparse.Namespace(surrogates="", run_root=str(tmp_path), label_store=str(tmp_path),
                              checkpoints=str(tmp_path))
    cfg = {"surrogates": {"models": ["pocket_preorg", "aff_delta"]},
           "promotion": {"model_id": "pocket_preorg"}}
    assert mod.build_service(cfg, args).models == ("pocket_preorg", "aff_delta")
    assert sorted(mod.surrogate_models(cfg, args)) == ["aff_delta", "pocket_preorg"]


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
    """`rome_example_dir` raises here rather than at import, naming where it looked.

    **BOTH variables have to go, and for a day only one did** (asteer item 173). Backlog 148's
    fix gave `rome_example_dir` a `$ROME_DIR` branch -- correctly, because nothing in the five
    checkouts exports `ASD_ROME_ROOT` -- and `delta_env_setup.sh:115`-`:118` exports `ROME_DIR`,
    so in the shell a campaign actually gets the "missing" checkout is never missing and this
    test failed. Measured both ways on `dt-login01`: 1 failed with the variable, 1 passed under
    `env -u ROME_DIR`. **`campaign_manager`'s `0 failed` floor is supposed to be a property of
    the code, not of whether somebody sourced the environment**, and the claim that it was --
    *"the one suite of the four whose result does not depend on the shell"* -- was TRUE when it
    was written, two days before that branch existed.

    The same fix IMPRESS's `tests/conftest.py` already took for the thread-cap keys.
    """
    monkeypatch.delenv("ASD_ROME_ROOT", raising=False)
    monkeypatch.delenv("ROME_DIR", raising=False)
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    monkeypatch.setattr(asd_workflows, "__file__", str(tmp_path / "a" / "b" / "c" / "w.py"))
    with pytest.raises(FileNotFoundError, match="set \\$ASD_ROME_ROOT"):
        asd_workflows.rome_example_dir(str(tmp_path / "nowhere"))


# ---------------------------------------------------------------------------
# the service, and the finite round that replaced the resident loop
# ---------------------------------------------------------------------------
#
# ~~the resident loop itself~~ -- asteer item 175 ended it. A resident workflow is charged the
# resources it holds times the time it has run, so Model B's stream was auto-cancelled at
# exactly thirty minutes of job `25094107` and the six design launches after it all failed.
# Serving a model for the length of a job is not a unit of work with a cost; it is a service,
# and it belongs to whoever owns the allocation. What stays a workflow is the decision AuCaM
# exists to make -- *submit this model for retraining* -- which is finite and has one.
#
# Both are driven against a stub `run_asd_surrogates_rome`, which is the only way to exercise
# them without Dragon: `manager.start()` and `start_training` are what need an allocation.
# ROME's real construction -- that each half builds alone -- is asserted in ROME's own suite
# and in `test_auto_train_is_off_on_every_surrogate` above; this is the body around it.


#: ROME's own key, copied so the stub can be built without importing ROME, and compared with
#: the real one by `test_the_republished_key_is_romes_own`. The rule `SURROGATE_MODELS`
#: follows: a copy is only honest while something compares it.
MODEL_VERSION_KEY = "model_version"


class _FakeFuture:
    """The four questions `_stream_future_states` asks a replica's future, and no loop.

    A real `asyncio.Future` would bind this fixture to whichever loop built it, and the states
    under test are terminal ones that no loop is going to reach.
    """

    def __init__(self, state: str) -> None:
        self.state = state

    def done(self) -> bool:
        return self.state != "PENDING"

    def cancelled(self) -> bool:
        return self.state == "CANCELLED"

    def exception(self):
        return RuntimeError("the stream task died") if self.state == "FAILED" else None


class _FakeTask:
    """A stream replica, as `_stream_future_states` reads one."""

    def __init__(self, state: str = "PENDING") -> None:
        self.task_fut = None if state == "NO-FUTURE" else _FakeFuture(state)


class _FakeStream:
    def __init__(self, tasks: list[_FakeTask] | None = None) -> None:
        self.name = "rome-stream"
        self._tasks = list(tasks or [_FakeTask()])

    def tasks_for(self, model_id: str) -> list[_FakeTask]:
        return list(self._tasks)


class _FakeManager:
    def __init__(self, status: list[str] | None = None,
                 tasks: list[_FakeTask] | None = None) -> None:
        self.started = self.stopped = 0
        #: Which id this manager serves; `_stub_rome` overwrites it per model.
        self.model_id = "pocket_preorg"
        self.rounds = 0
        self.data = SimpleNamespace(total_count=0)
        self.trainer = SimpleNamespace(rounds_completed=0, config=SimpleNamespace(auto_train=None))
        #: The handle the service publishes to the design client (asteer item 149). A sentinel
        #: rather than a stream: what is asserted is that THIS object reaches `bind_stream`,
        #: because the defect was that no object reached it at all.
        self.stream = _FakeStream(tasks)
        self.status = list(status or ["RUNNING"])
        #: ROME's manager namespace -- the channel `Trainer._publish` used to write and
        #: `StreamTask` reads. With training in another workflow, the service writes it.
        self.ns: dict = {}

    def report(self) -> dict:
        """ROME's own health, in the shape `Stream.report` returns it (asteer item 148).

        **Keyed on this manager's OWN id** (S1b). It was hardcoded to `pocket_preorg`, so once
        Model B was served under one id per property the service looked up a served id, found
        nothing, and read every stream as `status none` -- a healthy stream reported as silent
        and a dead one reported as nothing at all. `_stub_rome` sets `model_id` per manager.
        """
        return {"streams": {self.model_id: {
            "kind": "inference", "status": list(self.status),
            "tasks": 1, "pending": 0, "pending_observed_at": None,
            "model_version": self.rounds}}}

    async def start(self) -> None:
        self.started += 1

    async def stop(self) -> None:
        self.stopped += 1

    async def start_training(self, force: bool = False) -> str:
        self.rounds += 1
        self.trainer.rounds_completed = self.rounds
        return f"/ckpt/v{self.rounds}"


class _FakeReporter:
    """`emit`, which is all a non-IMPRESS block uses of `WorkflowReporter`."""

    def __init__(self, inbox: list | None = None) -> None:
        self.emitted: list[dict] = []
        self.inbox = list(inbox or [])

    async def emit(self, score: float = 0.0, metrics: dict | None = None) -> None:
        self.emitted.append(dict(metrics or {}))

    async def messages(self) -> list:
        out, self.inbox = self.inbox, []
        return out


class _FakeRomeSurrogateStream:
    """`RomeSurrogateStream` as far as the service is concerned: built from the manager's own
    stream and handed straight to `bind_stream`. The real class needs a live `rome.Stream`.

    `score` raises rather than returning: the service must never call it. `RomeSurrogateStream`
    is synchronous and "must never be called on the event loop that drives the stream"
    (`streams.py:234-252`); `preorg_score` calls it from a `local` pool thread instead.
    """

    def __init__(self, stream, model_id, *, timeout=30.0):
        self.stream, self.model_id, self.timeout = stream, model_id, float(timeout)

    def score(self, request):
        raise AssertionError("the surrogate service must not score on the stream's own loop")


#: **The id a service BINDS, which is not the id it trains** (S1b). Model B trains once under
#: `pocket_preorg` and is served under one id per property; the design client asks for these.
#: Tests about the binding lifecycle name this, tests about rounds name the trained id.
SERVED_B = "pocket_preorg.preorg_rmsd"


def _stub_rome(monkeypatch, manager, *, store_rows=0, accepted=0,
               serving_seen=None, training_seen=None):
    """A stand-in for ROME's example module, recording which HALF it was asked for.

    `streams` is stubbed beside it because the service imports it by bare name out of the
    example directory, and `rome_example_dir` is stubbed here -- so whether the real module
    were importable would depend on which test ran first. `impress_a` is NOT stubbed: the
    binding API is the thing under test, and a stub that accepts anything would pass a
    signature change straight through.
    """
    pytest.importorskip("impress_a.tools.asteer_design_agents")
    monkeypatch.setitem(sys.modules, "streams",
                        SimpleNamespace(RomeSurrogateStream=_FakeRomeSurrogateStream))
    monkeypatch.setitem(sys.modules, "rome",
                        SimpleNamespace(MODEL_VERSION_KEY=MODEL_VERSION_KEY))
    # **ONE SURROGATE PER model_id, because that is what production builds** (S1b). Model B is
    # served under one id per property since R2b, so a service brings up SEVERAL streams and
    # `build_serving` is called once for each; a stub handing the same manager to every id
    # would start it twice, report one id's health under another's name, and make
    # `service.serving(id)` meaningless -- the per-id state these tests assert on.
    #
    # The manager the caller passed is used for the FIRST id, so a test that configures it
    # (`tasks=[_FakeTask("FAILED")]`) still observes what it set up. Later ids get fresh
    # managers in the same shape.
    surrogates: dict = {}

    def _surrogate_for(model_id):
        if model_id not in surrogates:
            m = manager if not surrogates else _FakeManager(
                status=list(getattr(manager, "status", ["RUNNING"])),
                # Not every test's manager carries a `_FakeStream`: some substitute a bare
                # namespace to make a stream unaskable. A clone of one of those keeps the
                # default tasks, because what those tests assert is about the FIRST manager.
                tasks=list(getattr(manager.stream, "_tasks", []) or []) or None)
            # Every manager, the caller's included: its `report()` is keyed on this, and a
            # manager reporting under a different id than it serves is why the service read
            # `status none` for a stream that was running.
            m.model_id = model_id
            surrogates[model_id] = SimpleNamespace(
                model_id=model_id, manager=m,
                recorder=SimpleNamespace(version=3, artifact=""), corpus=None)
        return surrogates[model_id]

    def build_serving(flow, settings, model_id):
        if serving_seen is not None:
            serving_seen.append(settings)
        return _surrogate_for(model_id)

    def build_training(flow, settings, model_id):
        if training_seen is not None:
            training_seen.append(settings)
        manager.trainer.config.auto_train = False
        # **The TRAINED id, and it keeps the caller's manager** (S1b). A round is one per
        # model, not one per property -- that is the whole scope correction -- so the training
        # half must not go through the per-id expansion the serving half now uses.
        return _surrogate_for(model_id)

    stub = SimpleNamespace(
        Settings=lambda **kw: SimpleNamespace(**kw),
        build_serving=build_serving,
        build_training=build_training,
        refresh=lambda s: {"model_id": s.model_id, "store_rows": store_rows,
                           "accepted": accepted},
    )
    monkeypatch.setitem(sys.modules, "run_asd_surrogates_rome", stub)
    monkeypatch.setattr(asd_workflows, "rome_example_dir", lambda root=None: "/stub")
    return stub


def _service(tmp_path: Path, **over):
    kw = {
        "label_store": str(tmp_path / "labels"),
        "registry_root": str(tmp_path / "registry"),
        "checkpoint_root": str(tmp_path / "ckpt"),
        "output_dir": str(tmp_path),
        "poll_interval_s": 0.01,
        **over,
    }
    return asd_workflows.SurrogateService(("pocket_preorg",), **kw)


def _round(tmp_path: Path, **over):
    kw = {
        "label_store": str(tmp_path / "labels"),
        "registry_root": str(tmp_path / "registry"),
        "checkpoint_root": str(tmp_path / "ckpt"),
        "output_dir": str(tmp_path),
        "poll_interval_s": 0.01,
        **over,
    }
    return asd_workflows.make_round_block("pocket_preorg", **kw)


async def _polled(service, *, times: int = 2, timeout: float = 5.0):
    """Start the service, let its poll run `times` passes, then stop it as the driver does."""
    await service.start(object())
    for _ in range(times):
        await asyncio.wait_for(service.poll_once(), timeout=timeout)
    await service.stop()


# -- the service ------------------------------------------------------------


def test_the_service_binds_the_managers_own_stream_and_releases_it(tmp_path, monkeypatch):
    """asteer item 149, as the loop actually runs it rather than as the file reads.

    Job `24974004` aborted on `StreamUnavailable: no stream bound for model 'pocket_preorg'`
    while ROME's log said the stream had started: both halves existed and nothing a campaign
    ran connected them. The release matters as much as the bind -- a binding that outlives its
    stream turns a refusal into a 120-second timeout, which is the worse failure.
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

    asyncio.run(_polled(_service(tmp_path)))

    kinds = [c[0] for c in calls]
    assert kinds[0] == "bind" and "unbind" in kinds, (
        f"the service bound and released in the order {kinds}")
    _, model_id, stream = calls[0]
    assert model_id == SERVED_B
    assert stream.stream is manager.stream, "bound something other than ROME's live stream"
    assert stream.timeout > 30.0, (
        "the client would give up before `preorg_score`'s declared walltime_s of 120")
    assert manager.started == 1 and manager.stopped == 1
    with pytest.raises(design_client.StreamUnavailable):
        design_client.stream_for(SERVED_B)


def test_the_binding_exists_before_any_campaign_could_ask(tmp_path, monkeypatch):
    """What moving the service out BUYS, beyond the accounting (asteer item 175).

    `_await_stream` waits 120 s for a binding because the resident workflow was launched
    alongside the first design round and might not have bound yet. The service binds before
    the campaign is constructed, so that wait can now only fail because the service died --
    which is a different statement, and the one `_await_stream`'s message makes.
    """
    design_client = pytest.importorskip("impress_a.tools.asteer_design_agents")
    design_client.unbind_stream(SERVED_B)
    _stub_rome(monkeypatch, _FakeManager())
    service = _service(tmp_path)

    async def go():
        with pytest.raises(design_client.StreamUnavailable):
            design_client.stream_for(SERVED_B)
        await service.start(object())
        # The campaign has not been built, let alone started.
        assert design_client.stream_for(SERVED_B) is not None
        assert service.serving(SERVED_B)
        await service.stop()

    asyncio.run(go())


def test_a_stream_that_is_not_running_is_loud_in_the_log(tmp_path, monkeypatch, caplog):
    """asteer item 148 -- diagnosis, not a fix. Its cause is still unknown.

    In `24974004` ROME emitted two lines in twenty minutes and nothing at all when the stream
    task went to FAILED six seconds in. `status` is the field that would have named it.
    """
    _stub_rome(monkeypatch, _FakeManager(status=["FAILED"]))
    with caplog.at_level("INFO"):
        asyncio.run(_polled(_service(tmp_path)))

    lines = [r.getMessage() for r in caplog.records if "stream status" in r.getMessage()]
    assert lines, "a run that says nothing about its stream cannot diagnose item 148"
    assert "FAILED" in lines[0]
    assert any(r.levelname == "ERROR" for r in caplog.records
               if "stream status" in r.getMessage()), "a sick stream logged at INFO is a silence"


def test_the_service_unbinds_once_every_replica_has_ended(tmp_path, monkeypatch, caplog):
    """DECISION 3's TRUTH-TELLING HALF (asteer item 175): bound must mean answerable.

    The resident block logged a dead stream at ERROR and left the binding in place, so a
    campaign spent its wall discovering one design launch at a time that the handle it held
    had no task behind it -- 120.5 s a launch for the last 21 minutes of job `25094107`.
    """
    design_client = pytest.importorskip("impress_a.tools.asteer_design_agents")
    _stub_rome(monkeypatch, _FakeManager(tasks=[_FakeTask("FAILED")]))
    service = _service(tmp_path)

    async def go():
        await service.start(object())
        assert service.serving(SERVED_B), "it was never bound at all"
        with caplog.at_level("ERROR"):
            await service.poll_once()
        assert not service.serving(SERVED_B)
        with pytest.raises(design_client.StreamUnavailable):
            design_client.stream_for(SERVED_B)
        await service.stop()

    asyncio.run(go())
    assert any("EVERY STREAM REPLICA HAS ENDED" in r.getMessage() for r in caplog.records)


def test_one_sick_replica_in_a_group_does_not_unbind(tmp_path, monkeypatch):
    """A stream with a live replica still answers, and unbinding it would end a campaign that
    was working. The condition is EVERY replica terminal, not any."""
    _stub_rome(monkeypatch, _FakeManager(tasks=[_FakeTask("FAILED"), _FakeTask("PENDING")]))
    service = _service(tmp_path)

    async def go():
        await service.start(object())
        await service.poll_once()
        assert service.serving(SERVED_B)
        await service.stop()

    asyncio.run(go())


def test_a_stream_that_cannot_be_asked_is_not_declared_dead(tmp_path, monkeypatch):
    """`_stream_future_states` returns "" for a stream it could not read at all, and that is
    not evidence of death. Ending a campaign on a probe that failed is worse than running one
    on a stale answer -- which is why `_scorer_is_gone` swallows its own exception too."""
    manager = _FakeManager()
    manager.stream = SimpleNamespace(name="rome-stream")   # no `tasks_for`
    _stub_rome(monkeypatch, manager)
    service = _service(tmp_path)

    async def go():
        await service.start(object())
        await service.poll_once()
        assert service.serving(SERVED_B)
        await service.stop()

    asyncio.run(go())


def test_the_service_announces_a_newly_promoted_version_to_the_stream(tmp_path, monkeypatch):
    """THE SEAM BETWEEN THE TWO HALVES (asteer item 175).

    `Trainer._publish` made a checkpoint visible by writing `MODEL_VERSION_KEY` into the
    manager namespace, and `StreamTask` reads it there to decide whether to reload. With
    training in a separate workflow nothing writes that key any more, so the service writes it
    from the registry -- which `load_promoted` already treats as the authority.

    **Mutation: drop the republish and the stream serves the old version for ever**, which is
    a wrong answer that looks exactly like a right one.
    """
    manager = _FakeManager()
    _stub_rome(monkeypatch, manager)
    promoted = {"v": 0}
    monkeypatch.setattr(asd_workflows.SurrogateService, "_promoted_version",
                        lambda self, model_id: promoted["v"])
    service = _service(tmp_path)

    async def go():
        await service.start(object())
        assert manager.ns == {}, "nothing is promoted, so nothing is announced"
        promoted["v"] = 4
        await service.poll_once()
        assert manager.ns[MODEL_VERSION_KEY] == 4
        manager.ns.clear()
        await service.poll_once()
        assert manager.ns == {}, "announced a version the stream already has"
        await service.stop()

    asyncio.run(go())


def test_the_version_the_service_starts_from_is_the_registrys(tmp_path, monkeypatch):
    """A service that started from 0 would re-announce a version the stream already loaded on
    its first poll. `load_promoted` resolves the pointer when the task loads, so what is
    already promoted at start is already served."""
    _stub_rome(monkeypatch, _FakeManager())
    monkeypatch.setattr(asd_workflows.SurrogateService, "_promoted_version",
                        lambda self, model_id: 7)
    service = _service(tmp_path)
    asyncio.run(_polled(service))
    assert service._served[SERVED_B] == 7


@needs_rome
def test_the_republished_key_is_romes_own():
    """The copy above, compared. A service writing `version` into a namespace ROME reads
    `model_version` from would publish nothing and report success."""
    asd_workflows.rome_example_dir(str(ROME))
    import rome

    assert rome.MODEL_VERSION_KEY == MODEL_VERSION_KEY


def test_a_registry_that_says_nothing_never_demotes_a_running_stream(tmp_path, monkeypatch):
    """A registry with no pointer -- or one that could not be read -- reads 0, and 0 is not a
    demotion: announcing it would tell a stream serving v5 to go back to nothing.

    The guard is the comparison and not the read, which is why this asserts the announcement
    rather than the number: `_promoted_version` is allowed to answer 0, and `_republish` is
    what must do nothing with it.
    """
    manager = _FakeManager()
    _stub_rome(monkeypatch, manager)
    service = _service(tmp_path)

    async def go():
        await service.start(object())
        service._served[SERVED_B] = 5            # as if a round had published v5
        await service.poll_once()                 # the registry on disk has nothing
        assert manager.ns == {}
        await service.stop()

    asyncio.run(go())


def test_a_health_poll_that_never_returns_does_not_stop_the_service(
        tmp_path, monkeypatch, caplog):
    """THE PROPERTY IS THAT THE LOOP KEEPS GOING, not that the poll succeeds.

    asteer item 166. On 2026-12-07 (job 25077309) `manager.report()` stopped returning inside
    the campaign's own loop -- a Dragon ddict key scan over a sub-namespace the stream task
    pops from. Every coroutine that logs or reaps was on that loop, so the campaign went quiet
    for 31 minutes with no error and no shutdown line, and a finished `md_label.json` was never
    reaped: the round was missed by one label that was on disk. ROME no longer scans, but why
    that scan never returned is NOT established, so the call is bounded.

    **It matters MORE now, not less**: this poll is the driver's, and the driver is what holds
    the campaign. Remove the bound and this test hangs rather than fails.
    """
    manager = _HangingManager()
    _stub_rome(monkeypatch, manager)
    caplog.set_level(logging.ERROR)
    service = _service(tmp_path, stream_probe_timeout_s=0.05)

    async def go():
        await service.start(object())
        for _ in range(3):
            await asyncio.wait_for(service.poll_once(), timeout=10.0)
        # Still answerable: a poll that could not read the stream is not a dead stream.
        assert service.serving(SERVED_B)
        await service.stop()

    asyncio.run(go())
    assert manager.entered.is_set(), "the poll was never made at all"
    assert any("the loop was NOT held" in r.message for r in caplog.records), \
        "a bounded hang must say so, or it is another silence"
    manager.release.set()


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


def test_the_probe_pool_is_not_the_shared_default(tmp_path, monkeypatch):
    """One dedicated worker, because a stranded one in the default pool brings the
    silence back about twenty minutes later looking identical."""
    pool = asd_workflows._probe_pool()
    assert pool is asd_workflows._probe_pool(), "one pool per process"
    assert pool._max_workers == 1


def test_stopping_a_service_twice_is_not_an_error(tmp_path, monkeypatch):
    """The driver stops it in a `finally`, which may run after an exception that already
    stopped it. A teardown that raises on the way out loses the campaign's own error."""
    manager = _FakeManager()
    _stub_rome(monkeypatch, manager)
    service = _service(tmp_path)

    async def go():
        await service.start(object())
        await service.stop()
        await service.stop()

    asyncio.run(go())
    assert manager.stopped == 1


# -- the round --------------------------------------------------------------


def test_a_round_trains_once_and_exits(tmp_path, monkeypatch):
    """What a workflow IS, against what the resident one was: it ends.

    A round that did not end would be a service with a `spending_limit`, which is the defect
    item 175 is about wearing the new name.
    """
    manager = _FakeManager()
    manager.data.total_count = 12
    _stub_rome(monkeypatch, manager, store_rows=12, accepted=12)
    reporter = _FakeReporter()

    asyncio.run(asyncio.wait_for(_round(tmp_path)(reporter), timeout=5.0))

    assert manager.started == 1 and manager.stopped == 1
    assert manager.rounds == 1, f"{manager.rounds} round(s) for one launch"
    assert len(reporter.emitted) == 1
    report = reporter.emitted[0]
    assert report["workflow"] == "train_pocket_preorg"
    assert report["model_id"] == "pocket_preorg"
    assert report["corpus"] == 12
    assert report["published_version"] == 3
    assert report["rounds_completed"] == 1


def test_a_round_builds_the_training_half_and_no_stream(tmp_path, monkeypatch):
    """A round that brought a stream up would hold a GPU no design is scoring against, and two
    streams for one model is two answers to one question."""
    serving, training = [], []
    _stub_rome(monkeypatch, _FakeManager(), store_rows=4, accepted=4,
               serving_seen=serving, training_seen=training)
    manager_rows = _FakeManager()
    manager_rows.data.total_count = 4
    asyncio.run(asyncio.wait_for(_round(tmp_path)(_FakeReporter()), timeout=5.0))
    assert training and not serving, "a round asked for the serving half"
    assert not hasattr(training[0], "stream_gpus"), (
        "a round declared stream GPUs for a stream it does not start")


def test_a_round_rebuilds_the_corpus_from_the_store_before_training(tmp_path, monkeypatch):
    """Backlog 143's ordering, one process further out. `DataManager` REJECTS a duplicate
    rather than updating it, so a record an earlier round consumed keeps its old cluster id
    and a round that did not rebuild would split over a mixture of two groupings.

    **And the round needs no state from the service**: `consumed/` is on disk and the corpus
    is a view rebuilt from it, which is what makes the split cheap.
    """
    manager = _FakeManager()
    manager.data.total_count = 9
    order: list[str] = []
    stub = _stub_rome(monkeypatch, manager, store_rows=9, accepted=9)
    real_refresh = stub.refresh
    stub.refresh = lambda s: (order.append("refresh"), real_refresh(s))[1]
    real_train = manager.start_training

    async def train(force: bool = False):
        order.append("train")
        return await real_train(force=force)

    manager.start_training = train
    asyncio.run(asyncio.wait_for(_round(tmp_path)(_FakeReporter()), timeout=5.0))
    assert order == ["refresh", "train"]


def test_a_round_with_nothing_owed_does_not_train(tmp_path, monkeypatch):
    """`abfe_label` is unimplemented and `dg_corrected` is what A and C regress on (asteer
    backlog 132), so two of the three have nothing to train on. That is the state, and the
    honest thing is to report it and give the slot back."""
    manager = _FakeManager()          # total_count stays 0
    _stub_rome(monkeypatch, manager, store_rows=0, accepted=0)
    reporter = _FakeReporter()
    asyncio.run(asyncio.wait_for(_round(tmp_path)(reporter), timeout=5.0))
    assert manager.rounds == 0
    assert reporter.emitted[-1]["reason"] == "nothing_owed"
    assert manager.stopped == 1, "a round that trains nothing still gives its manager back"


def test_a_round_that_cannot_rebuild_still_runs(tmp_path, monkeypatch):
    """A round on a stale grouping beats no round, and an empty corpus is caught by the count
    below it either way. The diagnostic must not be the thing that fails the round."""
    manager = _FakeManager()
    manager.data.total_count = 3
    stub = _stub_rome(monkeypatch, manager)

    def boom(s):
        raise RuntimeError("the store moved")

    stub.refresh = boom
    reporter = _FakeReporter()
    asyncio.run(asyncio.wait_for(_round(tmp_path)(reporter), timeout=5.0))
    assert manager.rounds == 1


def test_a_round_that_overruns_is_reported_rather_than_waited_on(tmp_path, monkeypatch):
    """`_rome_round`'s lesson: in M2 (job 24534359) a round never completed and the campaign
    sat on it to the 4-hour wall, spending 16 GPU-hours on about two seconds of work, with
    nothing logged. The bound turns that into a reported failure."""
    manager = _FakeManager()
    manager.data.total_count = 5

    async def never(force: bool = False):
        await asyncio.sleep(60)

    manager.start_training = never
    _stub_rome(monkeypatch, manager)
    reporter = _FakeReporter()
    asyncio.run(asyncio.wait_for(
        _round(tmp_path, round_timeout_s=0.05)(reporter), timeout=5.0))
    assert reporter.emitted[-1]["round_timeout"] is True
    assert manager.stopped == 1, "a round that overran still gave its manager back"


def test_a_round_reports_its_own_cost(tmp_path, monkeypatch):
    """AuCaM prefers a workflow's own figure to `resources x time` (`_spent_so_far`), so a
    round that reports is charged for the round rather than for the slot -- which is item
    175's complaint answered at the other end as well.

    The GPU figure comes from `trainer_gpus` and the CPU figure from the resources the
    campaign gave this launch, because those are the two the declaration can be read against.
    """
    manager = _FakeManager()
    manager.data.total_count = 2
    _stub_rome(monkeypatch, manager)
    reporter = _FakeReporter()
    asyncio.run(asyncio.wait_for(
        _round(tmp_path, trainer_gpus=1)(reporter, {"resources": {"cpus": 8}}), timeout=5.0))
    report = reporter.emitted[-1]
    assert report["gpu_hours"] >= 0.0 and report["cpu_hours"] >= 0.0
    # The two dimensions come from ONE elapsed time scaled by the declared resources, which
    # is the relation worth pinning. `_billed` rounds each to 6 dp independently, so near zero
    # the relation survives only to that granularity: `cpu_hours` carries up to 5e-7 of
    # rounding error and `8 * gpu_hours` up to 8 x 5e-7, hence the derived absolute bound.
    # Without it this asserts 0.0 +/- 1e-12 and fails for any round slow enough to be timed --
    # which item 178's registry read made it, so the brittleness was exposed, not introduced.
    assert report["cpu_hours"] == pytest.approx(
        8 * report["gpu_hours"], rel=1e-6, abs=8 * 5e-7)
    assert report["status"] == "stopped"


# -- the campaign ends when its scorer is gone ------------------------------
#
# asteer item 175, decision 3.  Job `25094107` spent its last 21 minutes launching designs
# into an arm that could not score: every round on it ends in `preorg_score`, `_await_stream`
# refused each in 120.5 s, and nothing relaunched the stream.  There was nothing a further
# launch could produce.


def _scored_policy(**over):
    return AsdPolicy(surrogates=("pocket_preorg",), design_in_flight=0,
                     min_labels_per_round=0, scorer_model="pocket_preorg", **over)


def test_a_campaign_whose_scorer_is_gone_ends_and_says_which(caplog):
    """THE TEST THAT IS THE BUG. **Mutation: remove the check in `decide` and this campaign
    runs its whole cycle budget launching refusals**, which is `25094107`'s last 21 minutes."""
    ctrl = AsdController(_scored_policy(scorer_available=lambda model_id: False))
    with caplog.at_level("ERROR"):
        res = ctrl.decide({"running": {}, "queue_snapshot": None})
    assert res.terminate is True
    said = [r.getMessage() for r in caplog.records if "no longer served" in r.getMessage()]
    assert said and "pocket_preorg" in said[0], "a campaign must name what it ended for"


def test_the_reason_is_given_once(caplog):
    """A campaign ends for one reason, and repeating it every five seconds through shutdown is
    noise over the thing that matters."""
    ctrl = AsdController(_scored_policy(scorer_available=lambda model_id: False))
    with caplog.at_level("ERROR"):
        for _ in range(4):
            assert ctrl.decide({"running": {}, "queue_snapshot": None}).terminate
    assert len([r for r in caplog.records if "no longer served" in r.getMessage()]) == 1


def test_a_served_scorer_ends_nothing():
    ctrl = AsdController(_scored_policy(scorer_available=lambda model_id: True))
    assert ctrl.decide({"running": {}, "queue_snapshot": None}).terminate is False


def test_an_arm_that_needs_no_scorer_is_never_ended_for_missing_one():
    """The control arm declares no `preorg_score` stage and every mock chain has no stream at
    all. Ending those would be ending a campaign for the lack of something it never asks."""
    ctrl = AsdController(AsdPolicy(surrogates=("pocket_preorg",), design_in_flight=0,
                                   min_labels_per_round=0,
                                   scorer_available=lambda model_id: False))
    assert ctrl.decide({"running": {}, "queue_snapshot": None}).terminate is False


def test_a_check_that_cannot_answer_does_not_end_the_campaign(caplog):
    """A probe that raised is not evidence that the stream died, and this is the asymmetry the
    service's own `_unbind_if_dead` keeps: only a positive reading of EVERY replica terminal
    counts against a stream."""
    def boom(model_id):
        raise RuntimeError("the service is mid-teardown")

    ctrl = AsdController(_scored_policy(scorer_available=boom))
    assert ctrl.decide({"running": {}, "queue_snapshot": None}).terminate is False


def test_the_campaign_asks_the_service_and_the_arm_decides_whether_to(tmp_path, monkeypatch):
    """The wiring, end to end: `build_spec` reads the arm off the DESIGN SPEC and hands the
    controller the service's own answer. A `policy:` key could be told the opposite of what
    the campaign runs."""
    _stub_rome(monkeypatch, _FakeManager())
    service = _service(tmp_path)
    built = _build_spec(tmp_path, service=service)
    # The fixture's design spec does not exist, so this arm needs no scorer and says so
    # rather than guessing -- `scorer_for` returns "" for anything it cannot read.
    assert built.controller.p.scorer_model == ""
    assert built.controller.p.scorer_available == service.serving


def test_the_arm_is_read_from_the_spec_that_declares_the_stage(tmp_path, monkeypatch):
    """`scorer_for` itself: the same `PREORG_STAGE in spec.stages` test `_await_stream` makes,
    asked once at build time so the controller need not read a spec."""
    design_client = pytest.importorskip("impress_a.tools.asteer_design_agents")
    for stages, expected in (
            (["rfd3_anchored_design", "preorg_score"], design_client.MODEL_B),
            (["rfd3_design", "fastrelax"], ""),
    ):
        monkeypatch.setattr(asd_workflows, "_impress", lambda stages=stages: SimpleNamespace(
            load_spec=lambda path: SimpleNamespace(stages=stages)))
        assert asd_workflows.scorer_for("whatever.yaml") == expected


def test_an_unreadable_design_spec_does_not_end_campaigns(tmp_path, caplog):
    """`""` is the safe answer: it can only cost a campaign an end it would have had, never
    give one it should not have."""
    with caplog.at_level("WARNING"):
        assert asd_workflows.scorer_for(str(tmp_path / "nope.yaml")) == ""
    assert any("will not end itself" in r.getMessage() for r in caplog.records)


# -- the round's trainer counter (asteer item 178) ----------------------------------------


def _publish_versions(registry_root: str, model_id: str, versions) -> None:
    """Write real `vN/manifest.json` entries, so the test reads the registry and not a stub.

    `_seed_trainer_version` goes through `ModelRegistry.versions`, and a stub of that is a
    test of the stub: the thing under test is which NUMBER the registry on disk implies.
    """
    import json
    import os
    for v in versions:
        d = os.path.join(registry_root, model_id, f"v{v}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "manifest.json"), "w") as fh:
            json.dump({"model_id": model_id, "version": v}, fh)


def test_a_rounds_trainer_is_seeded_from_the_registry_not_from_its_fresh_ddict(tmp_path):
    """ITEM 178, AND THIS TEST IS JOB `25108025`'s BUG.

    `Trainer._publish` numbers a checkpoint `model_version + 1`, reading the counter from the
    manager namespace. That was right while the trainer was resident; item 175 made training a
    per-round workflow, so `build_training` allocates a FRESH namespace every round and the
    counter reads 0 every time. In `25108025` two rounds both logged `published v1` while the
    registry -- which numbers from disk -- correctly wrote v1 and v2.

    **Mutation: drop the seeding and this reads 0, so ROME numbers the next checkpoint v1 --
    a duplicate of one already on disk.**
    """
    pytest.importorskip("asteer.registry")
    registry_root = str(tmp_path / "registry")
    _publish_versions(registry_root, "pocket_preorg", [0, 1])
    manager = _FakeManager()
    s = SimpleNamespace(manager=manager)

    latest = asd_workflows._seed_trainer_version(s, "pocket_preorg", registry_root)

    assert latest == 1, "the newest published version on disk is v1"
    assert manager.ns[MODEL_VERSION_KEY] == 1, (
        "the trainer must number its next checkpoint v2, not v1 again")


def test_the_seed_reads_the_newest_version_rather_than_the_count(tmp_path):
    """A registry at v3 implies v4 next, whatever how many directories there are.

    Counting would be the easy wrong implementation and would agree with `max` on a dense
    registry -- so the fixture is deliberately SPARSE (v0 and v3, no v1 or v2), which is what
    a registry looks like after any publish that did not land.
    """
    pytest.importorskip("asteer.registry")
    registry_root = str(tmp_path / "registry")
    _publish_versions(registry_root, "pocket_preorg", [0, 3])
    manager = _FakeManager()

    latest = asd_workflows._seed_trainer_version(
        SimpleNamespace(manager=manager), "pocket_preorg", registry_root)

    assert latest == 3, "two entries, but the newest is v3"
    assert manager.ns[MODEL_VERSION_KEY] == 3


def test_a_cold_registry_leaves_the_counter_alone_so_the_first_version_is_v0(tmp_path):
    """The two numbering schemes differ by one at the very start, and that is not papered over.

    `preorg_train_wrapper._next_version` gives **v0** to the first publish into an empty
    registry, while `model_version + 1` cannot produce 0 at all. So on a cold registry the
    counter is left at its own default rather than written to something that would make the
    two agree -- there is no such value. In practice the prior is seeded as v0 before any
    round (item 164), so the cold case is the one that does not occur.
    """
    pytest.importorskip("asteer.registry")
    manager = _FakeManager()

    latest = asd_workflows._seed_trainer_version(
        SimpleNamespace(manager=manager), "pocket_preorg", str(tmp_path / "registry"))

    assert latest == 0
    assert manager.ns == {}, "nothing written: 0 is already the trainer's own default"


def test_an_unreadable_registry_does_not_fail_the_round(tmp_path, caplog):
    """A round that trains and publishes under a wrong LOG number beats no round at all, and
    the registry -- which the promotion gate reads -- numbers the artifact either way."""
    manager = _FakeManager()
    s = SimpleNamespace(manager=manager)

    with caplog.at_level("ERROR"):
        latest = asd_workflows._seed_trainer_version(s, "pocket_preorg", "\0 not a path")

    assert latest == 0
    assert manager.ns == {}


def test_a_design_waits_for_every_served_stream_not_the_trained_id(monkeypatch):
    """**The hour job `25392451` spent, and the sixth place naming the model** (S1b).

    `_await_stream` asked `stream_for(MODEL_B)` -- the TRAINED id. Since R2b nothing binds
    under it, so all 29 design launches refused after 120 s and the campaign produced nothing
    for a whole allocation, with both per-property streams RUNNING and heartbeating the entire
    time. It is the same stale question `serving()` was asked, one layer up, which is exactly
    where `_scorer_is_gone`'s own docstring says this test is made.

    A design must wait for EVERY served id, because `preorg_score` asks for every one of them.
    """
    import asyncio

    from asteer.promotion import promotable_ids

    from impress_a.tools import asteer_design_agents as design_client

    bound: set[str] = set()

    def _stream_for(model_id):
        if model_id not in bound:
            raise design_client.StreamUnavailable(model_id)
        return object()

    monkeypatch.setattr(design_client, "stream_for", _stream_for)
    spec = SimpleNamespace(stages=[asd_workflows.PREORG_STAGE])

    # The trained id alone is NOT enough -- that is the defect.
    bound.add(design_client.MODEL_B)
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(asd_workflows._await_stream(spec, 0.0))
    assert "pocket_preorg.preorg_rmsd" in str(exc.value)

    # One served id short is still not enough: a half-bound model cannot finish a round.
    served = promotable_ids(design_client.MODEL_B)
    bound.add(served[0])
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(asd_workflows._await_stream(spec, 0.0))
    assert served[1] in str(exc.value)

    # Every served id bound: the design proceeds.
    bound.update(served)
    asyncio.run(asd_workflows._await_stream(spec, 0.0))
