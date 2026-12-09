"""The three numbers that decide what an allocation buys, pinned to their reasons.

[179](asteer `plans/BACKLOG.md`), [180] and [181]. Each assertion here guards a decision the
user took on 2026-12-09, and each failure mode below has already cost at least one allocation:

- **179**: AuCaM holds a running workflow against the campaign budget at its FULL spending
  limit (`src/aucam/campaign.py:1262`-`:1268`), so two designs and one label reserved 36 of 40
  GPU-h while under 1 was spent. Measured in two jobs: the bandit offered no arm at all on 64 %
  of its scheduling decisions and two of four A100s sat at 0.00 utilisation for an hour.
- **180**: with `cpus: 8`, a `cpu_hours` limit is a wall clock of `limit/8` for any workflow
  that does not report its own usage, so `label` was capped at 30 minutes against a declared
  `max_wall_time_s` of 3600. A 5 ns label needs 40-66 minutes and could never have completed.
- **181**: production never declared `min_labels_per_round`, so it ran on a default of 8 while
  the shakedown set 2, and the production round path never executed once.

**Every assertion reads the SHIPPED `campaign.yaml`**, not a fixture, which is the convention
`test_delta_launcher.py` already follows and for the same reason: the defect was in that file,
and a test over a mock of it would have passed throughout.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

ASD = Path(__file__).parent.parent / "campaigns" / "asd_campaign"
CONFIG = ASD / "campaign_configs" / "campaign.yaml"
SHAKEDOWN = ASD / "campaign_configs" / "campaign_shakedown.yaml"

yaml = pytest.importorskip("yaml")


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


@pytest.fixture(scope="module")
def cfg() -> dict:
    return _load(CONFIG)


# ── 179: the budget has to clear what full concurrency reserves ─────────────────────────────


def test_the_budget_clears_what_full_concurrency_reserves(cfg):
    """`spending.gpu_hours` >= the reservations two of each arm would hold.

    This is the assertion that fails if anyone returns the config to the deadlock: AuCaM holds
    each in-flight workflow at its whole `spending_limit`, so the budget is a CONCURRENCY
    ceiling and not a spend guard. At 40 with a 20 GPU-h label limit, one label and two designs
    accounted for 90 % of the budget having spent under 1 %.
    """
    conc = int(cfg["max_concurrency_per_workflow"])
    wf = cfg["workflows"]
    reserved = sum(float(wf[name]["spending_limit"]["gpu_hours"]) * conc
                   for name in ("design", "label"))
    budget = float(cfg["spending"]["gpu_hours"])
    assert budget >= reserved, (
        f"spending.gpu_hours={budget} cannot hold {conc} design + {conc} label launches "
        f"({reserved} GPU-h of reservations). The campaign would deadlock on reservations "
        f"with almost nothing spent -- asteer item 179."
    )


def test_the_budget_is_not_a_spend_guard_and_the_comment_says_so(cfg):
    """A reader must not mistake the raised budget for permission to spend more.

    Four GPUs for four hours is 16 GPU-h of hardware; this budget is deliberately far above
    anything an allocation can spend, and the wall is what stops the run
    (`goal_promotions: null`). If someone ever sets a goal, that reasoning needs revisiting.
    """
    assert cfg["policy"]["goal_promotions"] is None, (
        "goal_promotions is no longer null, so the wall is no longer the only thing that ends "
        "the campaign -- re-read why `spending` was sized as a reservation ceiling."
    )


# ── 180: no cpu_hours limit may be a shorter wall than the one declared beside it ───────────


@pytest.mark.parametrize("name", ["design", "label", "train_lig_anchor",
                                  "train_pocket_preorg", "train_aff_delta"])
def test_cpu_hours_is_not_a_secret_shorter_wall(cfg, name):
    """`cpu_hours` >= `max_wall_time_s`/3600 x `cpus`, or the declared wall is unreachable.

    A workflow that does not report its own usage is charged `resources x time`, so a
    `cpu_hours` limit of L with C cpus cancels it after L/C hours whatever `max_wall_time_s`
    says. `train_*` already satisfied this; `design` and `label` did not.
    """
    spec = cfg["workflows"].get(name)
    if spec is None:
        pytest.skip(f"{name} is not declared in this config")
    limit = spec.get("spending_limit") or {}
    if "cpu_hours" not in limit:
        pytest.skip(f"{name} declares no cpu_hours limit, so it cannot be a secret wall")
    cpus = float((spec.get("resources") or {}).get("cpus", 0))
    wall_h = float(spec.get("max_wall_time_s", math.inf)) / 3600.0
    need = wall_h * cpus
    assert float(limit["cpu_hours"]) >= need, (
        f"{name}: cpu_hours={limit['cpu_hours']} with cpus={cpus:.0f} cancels at "
        f"{float(limit['cpu_hours'])/cpus:.2f} h, but max_wall_time_s declares {wall_h:.2f} h. "
        f"Needs >= {need:.1f} -- asteer item 180."
    )


# ── 179 again, from the other side: the label limit is the admission interlock's number ─────


def test_the_label_limit_still_clears_ten_times_the_declared_cost(cfg):
    """`label.spending_limit.gpu_hours` >= 10 x md_label's declared cost.

    `_narrow_budget` makes this limit the label campaign's own budget, where an unseen pattern
    is capped at 10 % of the budget still available. Lowering it to "tidy up" the reservation
    arithmetic re-opens item 138: the chain is refused at admission and retried to the wall,
    which has already cost an A100 allocation (job 24877098).
    """
    declared = 1.8          # md_label's declaration, measured 2026-12-02 by job 24877649
    fraction = 0.10         # impress_a/compose/interlock.py:51
    limit = float(cfg["workflows"]["label"]["spending_limit"]["gpu_hours"])
    assert limit >= declared / fraction, (
        f"label gpu_hours={limit} is below {declared}/{fraction} = {declared/fraction}, so an "
        f"unseen md_label pattern is refused at admission -- asteer item 138. Lower md_label's "
        f"DECLARATION first if this number needs to come down."
    )


# ── 181: production must declare the round threshold rather than inherit a default ──────────


def test_production_declares_the_round_threshold_explicitly(cfg):
    """It ran on a default of 8 while the shakedown set 2, so the path never executed.

    The counter it is compared against (`labels_written`) resets every job, so the threshold
    has to be reachable inside ONE allocation.
    """
    assert "min_labels_per_round" in cfg["policy"], (
        "production does not declare policy.min_labels_per_round, so it inherits AsdPolicy's "
        "default of 8 while the shakedown overrides it -- asteer item 181. A shakedown that "
        "fires rounds is then no evidence that production will."
    )
    assert int(cfg["policy"]["min_labels_per_round"]) >= 1


def test_the_shakedown_does_not_sit_above_production(cfg):
    """A shakedown may change when to stop and how much to sample -- not the wiring.

    If the shakedown's threshold were the higher of the two, it would be testing a path
    production never takes, which is the failure 181 records.
    """
    if not SHAKEDOWN.is_file():
        pytest.skip("no shakedown config in this checkout")
    shake = _load(SHAKEDOWN)
    if "min_labels_per_round" not in (shake.get("policy") or {}):
        pytest.skip("the shakedown does not override the threshold")
    assert int(shake["policy"]["min_labels_per_round"]) <= \
        int(cfg["policy"]["min_labels_per_round"])
