"""The campaigns' own decision code.

The campaigns are the larger half of this repository and the least covered, and
the last two scans found their bugs in exactly the files no test imports.  These
cover the arithmetic that decides what a campaign runs: ROSE's split of a
target's cpus between its learners, and IMPECCABLE's pose bias.

IMPECCABLE's funnel imports the mini-app, which is not a dependency of this
repository, so the modules it needs are stubbed.  Only ``fg_bias`` is tested
here and it touches nothing but its own config values, so the stubs cannot make
it pass for the wrong reason.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

CAMPAIGNS = Path(__file__).resolve().parents[1] / "campaigns"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── ROSE: a target's cpus, split between its learners by rank ────────────────


@pytest.fixture
def policy():
    mod = _load("rose_ranked_bandit", CAMPAIGNS / "rose_campaign" / "ranked_bandit.py")
    return mod.RankedBanditPolicy()


def _ranked_group(policy, n: int) -> list[str]:
    """`n` learners, every one with a reward, best first."""
    group = [f"L{i}" for i in range(n)]
    policy._arms = {g: {"n": 5, "mean": 1.0 - 0.1 * i} for i, g in enumerate(group)}
    return group


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 8, 12])
@pytest.mark.parametrize("share", [0.1, 0.5, 1.0, 2.0, 2.4, 6.0, 12.0])
def test_the_best_ranked_learner_always_gets_the_most(policy, n, share) -> None:
    # What the ranking is for.  The cost of giving every learner min_cpus used
    # to come off the best-ranked learner alone, which dropped it below its
    # neighbour once there were enough learners -- at 8 learners and a share of
    # 1.0 the best got 0.19 against the second's 0.20.
    group = _ranked_group(policy, n)
    parts = [policy.parts(group, share)[g] for g in group]
    assert parts == sorted(parts, reverse=True)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 8, 12])
@pytest.mark.parametrize("share", [1.0, 2.0, 2.4, 6.0, 12.0])
def test_the_parts_fit_in_the_share(policy, n, share) -> None:
    # Except when the share cannot give every learner the minimum, which the
    # test below covers: there, a minimum each is the best there is.
    if policy.min_cpus * n > share:
        pytest.skip(f"{n} learners cannot each have {policy.min_cpus} of {share}")
    group = _ranked_group(policy, n)
    assert sum(policy.parts(group, share).values()) <= share + 1e-9


@pytest.mark.parametrize("n", [2, 6, 12])
def test_no_learner_is_given_less_than_the_minimum(policy, n) -> None:
    group = _ranked_group(policy, n)
    assert all(c >= policy.min_cpus for c in policy.parts(group, 2.0).values())


def test_more_learners_than_cpus_gives_each_the_minimum(policy) -> None:
    # The share cannot cover a minimum each; an equal minimum is the best
    # there is, and the controller is asking for more than it has.
    group = _ranked_group(policy, 20)
    parts = policy.parts(group, 1.0)
    assert set(parts.values()) == {policy.min_cpus}


def test_the_parts_follow_the_ranking_not_the_order_asked_for(policy) -> None:
    group = _ranked_group(policy, 4)
    policy._arms["L3"]["mean"] = 9.0  # the last learner is now the best
    parts = policy.parts(group, 4.0)
    assert parts["L3"] == max(parts.values())


# ── IMPECCABLE: the pose bias an S3-FG set still carries ─────────────────────


@dataclass
class _PoseCfg:
    pose_bias: float = 1.0
    pose_decay: float = 0.5
    pose_refine: float = 0.1


@pytest.fixture
def funnel_module(monkeypatch):
    """funnel.py with the mini-app stubbed; only fg_bias is exercised."""
    chem = types.ModuleType("impeccable.chem")
    rng = types.ModuleType("impeccable.rng")
    rng.mix = lambda *a, **k: 0
    state = types.ModuleType("impeccable.state")
    state.JobState = type("JobState", (), {})
    state.TargetState = type("TargetState", (), {})
    pkg = types.ModuleType("impeccable")
    pkg.chem, pkg.rng, pkg.state = chem, rng, state
    for name, mod in (
        ("impeccable", pkg),
        ("impeccable.chem", chem),
        ("impeccable.rng", rng),
        ("impeccable.state", state),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return _load("impeccable_funnel", CAMPAIGNS / "impeccable_campaign" / "funnel.py")


def _bias(funnel_module, cfg):
    """fg_bias on a Funnel that was never built: it reads only cfg."""
    stub = funnel_module.Funnel.__new__(funnel_module.Funnel)
    stub.cfg = cfg
    return funnel_module.Funnel.fg_bias.fget(stub)


def test_the_pose_bias_decays_to_the_refinement_floor(funnel_module) -> None:
    # 1.0 -> 0.5 -> 0.25 -> 0.125, the first that leaves 0.0625 <= 0.1.
    assert _bias(funnel_module, _PoseCfg()) == pytest.approx(0.0625)


@pytest.mark.parametrize(
    "cfg",
    [
        _PoseCfg(pose_decay=1.0),  # never shrinks
        _PoseCfg(pose_decay=1.5),  # grows
        _PoseCfg(pose_refine=0.0),  # no floor to reach
        _PoseCfg(pose_refine=-1.0),
        _PoseCfg(pose_decay=0.0),  # shrinks to nothing in one step
    ],
)
def test_a_decay_that_never_reaches_the_floor_is_refused(funnel_module, cfg) -> None:
    # These used to loop for ever: the campaign stopped making progress with no
    # error of any kind.  Both values come from the mini-app's workload file,
    # which an override can change, so the check is here rather than at load.
    #
    # Run it with a deadline: if the check is ever removed, this test says so
    # instead of hanging the suite.
    box: list = []

    def call() -> None:
        try:
            box.append(("ok", _bias(funnel_module, cfg)))
        except Exception as exc:  # noqa: BLE001 - the point is which one
            box.append(("raised", exc))

    worker = threading.Thread(target=call, daemon=True)
    worker.start()
    worker.join(timeout=10)
    assert not worker.is_alive(), f"fg_bias did not return for {cfg} — the loop is unbounded"
    assert box and box[0][0] == "raised", f"expected a refusal for {cfg}, got {box}"
    assert isinstance(box[0][1], ValueError)
