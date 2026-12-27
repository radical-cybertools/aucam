"""Tier 0 — every campaign still builds a valid CampaignSpec.

Seconds to run, no science packages, and it catches the most embarrassing class
of breakage: a campaign that passes a field the models no longer have. Two real
examples from one afternoon -- `capacity={"cpus": 2}` in orbit_campaign and
`target_utilization` in impress_campaign -- would both have failed here at once,
where the unit suite said nothing because it imports no campaign.

This tier runs with the normal suite. The tiers that actually execute a campaign
are marked `slow` and sit in test_campaign_runs.py.
"""

from __future__ import annotations

import pytest

from aucam import CampaignSpec
from aucam._campaign_support import _charge_rate
from tests.acceptance.campaigns import ALL, Campaign, build_spec, directory

SPEC_BUILDERS = [c for c in ALL if not c.no_build_spec]


def _id(c: Campaign) -> str:
    return c.name


def _require(c: Campaign) -> None:
    """Skip when this checkout cannot build the campaign at all.

    `external` is a package this checkout does not carry; `needs` are ordinary
    dependencies, in the dev extra so CI covers the campaign and named here so a
    leaner install skips it rather than reporting a failure that says nothing
    about the campaign.
    """
    if c.external:
        pytest.skip(f"{c.name} needs {c.external}")
    for module in c.needs:
        pytest.importorskip(module, reason=f"{c.name} imports {module}")


@pytest.mark.parametrize("campaign", SPEC_BUILDERS, ids=_id)
def test_campaign_builds_a_valid_spec(campaign: Campaign):
    _require(campaign)
    spec = build_spec(campaign)
    assert isinstance(spec, CampaignSpec)
    assert spec.workflows, "a campaign with no workflow types can do nothing"
    assert spec.controller is not None


@pytest.mark.parametrize("campaign", SPEC_BUILDERS, ids=_id)
def test_every_type_can_be_charged(campaign: Campaign):
    """A type no charge rate can be derived for is charged only what it reports;
    if it reports nothing AuCaM sets it aside mid-campaign. Catching that here is
    worth more than discovering it an hour into a run.

    Asked of _charge_rate rather than of the two fields: a non-empty resources is
    not the same as a chargeable one, since {"llm_tokens": 2000} and {"cpus": 0}
    both read as a declaration and yield no rate at all.
    """
    _require(campaign)
    spec = build_spec(campaign)
    if not spec.budget.spending:
        pytest.skip("no spending limits, so nothing has to be chargeable")
    unchargeable = [w.name for w in spec.workflows if not _charge_rate(w.resources, w.cost_rate)]
    assert not unchargeable, (
        f"{campaign.name}: {unchargeable} declare no amount a charge rate comes from, "
        f"while the campaign limits {sorted(spec.budget.spending)}"
    )


@pytest.mark.parametrize("campaign", SPEC_BUILDERS, ids=_id)
def test_spending_limits_are_not_larger_than_the_campaign_budget(campaign: Campaign):
    """One run that may spend the whole campaign budget is almost always a typo,
    and it only shows up as a campaign that launches once and stops."""
    _require(campaign)
    spec = build_spec(campaign)
    for wf in spec.workflows:
        for dim, limit in spec.budget.spending.items():
            own = wf.spending_limit.get(dim)
            if own is not None and limit:
                assert own <= limit, (
                    f"{campaign.name}/{wf.name}: spending_limit[{dim}]={own} is above "
                    f"the whole campaign's {limit}"
                )


def test_the_registry_matches_what_is_on_disk():
    """A campaign added to campaigns/ but not to this list would be tested by
    nothing, and the gap would be invisible."""
    on_disk = {
        p.name for p in directory(ALL[0]).parent.iterdir() if (p / "run_campaign.py").exists()
    }
    known = {c.name for c in ALL}
    assert on_disk == known, f"not in the acceptance registry: {sorted(on_disk - known)}"
