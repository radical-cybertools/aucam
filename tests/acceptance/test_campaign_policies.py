"""Tier 1 — every campaign's policy and controller actually run.

Tier 0 builds each campaign's spec, which catches a field the models no longer
have. It does not call anything the campaign wrote. That gap cost a whole
campaign: `impeccable_campaign/scheduler.py` read `ctx.free`, which
`SizingContext` does not have, so every `size()` call raised `AttributeError`
and the campaign could not launch a single workflow. Building its spec
succeeded, `py_compile` succeeded, and the unit suite imports no campaign, so
only a real run found it.

This tier calls `size()`, `select()` and `decide()` with the contexts AuCaM
builds for them, and asserts what the engine relies on: a policy returns an
allocation or None, a controller returns a PolicyResult, and neither raises.
It is a test of the campaigns, not of AuCaM -- the behaviour of the default
policy belongs to the unit suite.

What it does not reach: branches behind state a policy builds up over a
campaign. rose's RankedBanditPolicy only splits CPUs once every arm in a group
has a recorded reward, so no context assembled here gets past that gate --
reaching it means either running the campaign or reading the policy's private
attributes, and a test that does the latter breaks whenever the policy is
rewritten. Those branches belong to the run tier.

Seconds to run, no science packages, so it runs with the normal suite.
"""

from __future__ import annotations

import pytest

from aucam import CampaignController
from aucam.controller import PolicyResult
from aucam.reporter import WorkflowReport
from aucam.scheduler import (
    BanditSchedulingPolicy,
    SchedulingContext,
    SizingContext,
)
from aucam.types import Allocation, LaunchPriority, LaunchRequest, QueueSnapshot, TelemetrySnapshot
from tests.acceptance.campaigns import ALL, Campaign, built_spec, directory

POLICY_CAMPAIGNS = [c for c in ALL if not c.no_build_spec]


def _id(c: Campaign) -> str:
    return c.name


def _require(c: Campaign) -> None:
    if c.external:
        pytest.skip(f"{c.name} needs {c.external}")
    for module in c.needs:
        pytest.importorskip(module, reason=f"{c.name} imports {module}")


def _policy(spec):
    """The policy this campaign runs under, default included.

    CampaignManager falls back to BanditSchedulingPolicy, so a campaign that
    names none is still exercised through the path it really takes.
    """
    return (
        spec.scheduling_policy if spec.scheduling_policy is not None else BanditSchedulingPolicy()
    )


def _request(wfc, **kw) -> LaunchRequest:
    return LaunchRequest(
        workflow_type=wfc.name,
        priority=LaunchPriority.NORMAL,
        enqueued_at=0.0,
        campaign_name="tier1",
        requester="tier1",
        **kw,
    )


def _sizing_context(wfc, spec, **over) -> SizingContext:
    """What `_launch` passes to `size()`, with nothing learned yet.

    The first launch of a campaign is the case every campaign must survive:
    no history, so `learned_cost`, `learned_resources` and `raised` are empty
    and a policy has only the type's own declaration to work from.
    """
    start = Allocation(
        spending_limit={k: float(v) for k, v in wfc.spending_limit.items() if v is not None},
        resources={k: float(v) for k, v in wfc.resources.items() if v is not None},
    )
    kw = dict(
        proposal=Allocation(
            spending_limit=dict(start.spending_limit), resources=dict(start.resources)
        ),
        learned_cost={},
        remaining={k: float(v) for k, v in spec.budget.spending.items()},
        queued=1,
        learned_resources={},
        by_type={},
        requested=Allocation(),
        start=start,
        raised={},
        allocations=[],
        learn=wfc.learn,
    )
    kw.update(over)
    return SizingContext(**kw)


def _scheduling_context(spec, **over) -> SchedulingContext:
    kw = dict(
        running_by_type={},
        max_concurrency=spec.budget.max_concurrent_workflows,
        max_concurrency_per_type=spec.budget.max_concurrency_per_workflow,
        telemetry=TelemetrySnapshot(),
        history=[],
        policy_cycles=1,
        campaign_name="tier1",
        budget_remaining_fraction=1.0,
        max_running_by_type={w.name: w.max_running for w in spec.workflows if w.max_running},
        budget_left={k: float(v) for k, v in spec.budget.spending.items()},
    )
    kw.update(over)
    return SchedulingContext(**kw)


def _observation(spec, **over) -> dict:
    """The campaign's own first-cycle observation, through its observe().

    Built by the controller rather than written out here, so it stays the
    shape AuCaM passes even when that shape changes.
    """
    kw = dict(
        queue_snapshot=QueueSnapshot(total_queued=0, by_priority={}, by_type={}, oldest_wait_s=0.0),
        budget={
            "limits": {k: float(v) for k, v in spec.budget.spending.items()},
            "spent": {},
            "in_flight": {},
            "burn": {
                k: {"remaining": float(v), "fraction_left": 1.0}
                for k, v in spec.budget.spending.items()
            },
            "by_type": {},
        },
        running={},
        live_reports={},
        telemetry=TelemetrySnapshot(),
        wf_types={},
        learned_cost={},
        allocations=[],
        wf_spend={},
        tasks=None,
        load=None,
        quarantined={},
    )
    kw.update(over)
    ctrl = spec.controller
    try:
        return ctrl.observe(**kw)
    except TypeError:
        # A controller with a narrower observe(); the base accepts everything.
        return CampaignController.observe(ctrl, **kw)


def _check_allocation(alloc, who: str) -> None:
    assert isinstance(alloc, Allocation), f"{who}: size() returned {type(alloc).__name__}"
    for field, amounts in (
        ("spending_limit", alloc.spending_limit),
        ("resources", alloc.resources),
    ):
        assert isinstance(amounts, dict), f"{who}: {field} is {type(amounts).__name__}"
        for dim, value in amounts.items():
            assert isinstance(dim, str), f"{who}: {field} has a non-string key {dim!r}"
            assert isinstance(value, (int, float)) and not isinstance(value, bool), (
                f"{who}: {field}[{dim}] is {value!r}"
            )
            assert value >= 0, f"{who}: {field}[{dim}] is negative ({value})"


@pytest.mark.parametrize("campaign", POLICY_CAMPAIGNS, ids=_id)
def test_the_policy_sizes_every_workflow_type(campaign: Campaign):
    """The call that was broken in impeccable_campaign for as long as nobody ran it."""
    _require(campaign)
    with built_spec(campaign) as spec:
        policy = _policy(spec)
        for wfc in spec.workflows:
            ctx = _sizing_context(wfc, spec)
            alloc = policy.size(_request(wfc), ctx)
            if alloc is None:
                continue  # a policy may refuse a launch; that is a decision
            _check_allocation(alloc, f"{campaign.name}/{wfc.name}")


@pytest.mark.parametrize("campaign", POLICY_CAMPAIGNS, ids=_id)
def test_the_policy_sizes_a_type_it_has_seen_before(campaign: Campaign):
    """Learned amounts take a different branch from the first launch.

    A policy that reads `learned_resources` or `by_type` only once the campaign
    is under way would pass the test above and fail in the twentieth minute.
    """
    _require(campaign)
    with built_spec(campaign) as spec:
        policy = _policy(spec)
        for wfc in spec.workflows:
            learned_cost = {k: float(v) * 0.5 for k, v in wfc.spending_limit.items()}
            learned_res = {k: float(v) for k, v in wfc.resources.items()}
            ctx = _sizing_context(
                wfc,
                spec,
                learned_cost=learned_cost,
                learned_resources=learned_res,
                queued=3,
                by_type={
                    wfc.name: {
                        "completed": 4,
                        "spent": learned_cost,
                        "cost_per_completed": learned_cost,
                        "mean_score": 0.5,
                    }
                },
            )
            alloc = policy.size(_request(wfc), ctx)
            if alloc is None:
                continue
            _check_allocation(alloc, f"{campaign.name}/{wfc.name} (learned)")


@pytest.mark.parametrize("campaign", POLICY_CAMPAIGNS, ids=_id)
def test_the_policy_selects_from_a_queue(campaign: Campaign):
    """select() decides what launches; a policy that raises here launches nothing."""
    _require(campaign)
    with built_spec(campaign) as spec:
        policy = _policy(spec)
        candidates = [_request(wfc) for wfc in spec.workflows]
        chosen = policy.select(candidates, _scheduling_context(spec))
        assert isinstance(chosen, list), f"select() returned {type(chosen).__name__}"
        ids_in = {id(c) for c in candidates}
        for req in chosen:
            assert id(req) in ids_in, "select() returned a request it was not given"


@pytest.mark.parametrize("campaign", POLICY_CAMPAIGNS, ids=_id)
def test_the_controller_decides_on_the_first_cycle(campaign: Campaign):
    """The first decide() of a campaign, with nothing running and nothing spent."""
    _require(campaign)
    with built_spec(campaign) as spec:
        result = spec.controller.decide(_observation(spec))
        assert isinstance(result, PolicyResult), f"decide() returned {type(result).__name__}"
        known = {w.name for w in spec.workflows}
        for req in result.launch_requests:
            assert isinstance(req, LaunchRequest), (
                f"{campaign.name}: launch_requests holds a {type(req).__name__}"
            )
            assert req.workflow_type in known or any(
                w.name == req.workflow_type for w in result.add_workflows
            ), f"{campaign.name}: asked to launch unknown type {req.workflow_type!r}"


@pytest.mark.parametrize("campaign", POLICY_CAMPAIGNS, ids=_id)
def test_the_controller_decides_with_work_in_flight(campaign: Campaign):
    """A later cycle: a workflow running, a report in, and part of the budget gone.

    Controllers branch on `live_reports`, `wf_spend` and the burn-down, and
    those branches are the ones a first-cycle test never reaches.
    """
    _require(campaign)
    with built_spec(campaign) as spec:
        wfc = spec.workflows[0]
        wf_id = f"{wfc.name}.tier1"
        half = {k: float(v) * 0.5 for k, v in spec.budget.spending.items()}
        obs = _observation(
            spec,
            running={wfc.name: 1},
            wf_types={wf_id: wfc.name},
            live_reports={wf_id: WorkflowReport(wf_id=wf_id, score=0.5, iteration=2, metrics={})},
            wf_spend={wf_id: {k: float(v) * 0.25 for k, v in wfc.spending_limit.items()}},
            budget={
                "limits": {k: float(v) for k, v in spec.budget.spending.items()},
                "spent": half,
                "in_flight": {},
                "burn": {
                    k: {"remaining": float(v) * 0.5, "fraction_left": 0.5}
                    for k, v in spec.budget.spending.items()
                },
                "by_type": {
                    wfc.name: {
                        "completed": 2,
                        "spent": half,
                        "cost_per_completed": half,
                        "mean_score": 0.5,
                    }
                },
            },
            telemetry=TelemetrySnapshot(running_wall_s={wf_id: 30.0}),
        )
        result = spec.controller.decide(obs)
        assert isinstance(result, PolicyResult), f"decide() returned {type(result).__name__}"
        for stopped in result.decisions:
            assert stopped == wf_id, (
                f"{campaign.name}: decided about {stopped!r}, which is not running"
            )


# ---------------------------------------------------------------------------
# The policies a campaign wrote itself
# ---------------------------------------------------------------------------
#
# Most campaigns leave `scheduling_policy=None` in their default spec and take
# AuCaM's bandit, so a policy the campaign wrote is reached only through its own
# `make_policy()` -- behind a CLI flag the tests above never set. Exercising the
# factory covers what the spec does not.


def _scheduler_module(c: Campaign):
    """A campaign's scheduler.py, imported without the campaign's science package.

    impeccable's scheduler needs only `DEPTH` from funnel.py, and DEPTH is a
    literal, so the real value is read from the source rather than written out
    here -- this cannot pass against a value the campaign no longer uses.
    """
    import ast
    import importlib.util
    import sys
    import types

    d = directory(c)
    path = d / "scheduler.py"
    if not path.exists():
        pytest.skip(f"{c.name} has no scheduler.py")

    saved_funnel = sys.modules.get("funnel")
    stubbed = False
    funnel = d / "funnel.py"
    if funnel.exists():
        tree = ast.parse(funnel.read_text())
        consts = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", None)
            and n.targets[0].id.isupper()
            and isinstance(n.value, (ast.Dict, ast.List, ast.Tuple, ast.Constant, ast.Set))
        }
        stub = types.ModuleType("funnel")
        for k, v in consts.items():
            setattr(stub, k, v)
        sys.modules["funnel"] = stub
        stubbed = True

    sys.path.insert(0, str(d))
    name = f"{c.name}__scheduler"
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        if str(d) in sys.path:
            sys.path.remove(str(d))
        sys.modules.pop(name, None)
        if stubbed:
            if saved_funnel is None:
                sys.modules.pop("funnel", None)
            else:
                sys.modules["funnel"] = saved_funnel


def _make_policy(c: Campaign, name: str):
    module = _scheduler_module(c)
    if not hasattr(module, "make_policy"):
        pytest.skip(f"{c.name}/scheduler.py has no make_policy()")
    try:
        return module.make_policy(name, **c.policy_kwargs)
    except ImportError as exc:  # an optional policy backend (ADR, an LLM client)
        pytest.skip(f"{c.name} policy {name!r} needs {exc.name or exc}")


def _type_names(c: Campaign) -> tuple[str, ...]:
    """The campaign's own workflow type names.

    From its spec where that can be built, and from the registry where it
    cannot: a policy that singles out its own types (demo's AllocationLearner
    scales only the sims) does nothing at all for a name it does not know, so
    invented names would walk straight past the code under test.
    """
    if c.type_names:
        return c.type_names
    with built_spec(c) as spec:
        return tuple(w.name for w in spec.workflows)


OWN_POLICIES = [(c, name) for c in ALL for name in c.policies]


@pytest.mark.parametrize(
    "campaign,policy_name", OWN_POLICIES, ids=[f"{c.name}-{n}" for c, n in OWN_POLICIES]
)
def test_every_policy_the_campaign_offers_sizes_and_selects(campaign: Campaign, policy_name: str):
    """size() and select() on each policy the campaign's own factory can return.

    `external` is not a reason to skip: a scheduler.py that imports only aucam
    runs here whether or not the science package is installed, and
    impeccable_campaign -- whose `ctx.free` broke every launch it ever made --
    is exactly such a case.
    """
    policy = _make_policy(campaign, policy_name)
    who = f"{campaign.name}/{policy_name}"

    types_to_try = _type_names(campaign)
    requests = []
    for t in types_to_try:
        start = Allocation(spending_limit={"cpu_hours": 1.0}, resources={"cpus": 2.0})
        req = LaunchRequest(
            workflow_type=t,
            priority=LaunchPriority.NORMAL,
            enqueued_at=0.0,
            campaign_name="tier1",
            context={"compounds": [0, 1, 2]},
        )
        requests.append(req)
        ctx = SizingContext(
            proposal=Allocation(
                spending_limit=dict(start.spending_limit), resources=dict(start.resources)
            ),
            learned_cost={},
            remaining={"cpu_hours": 10.0},
            queued=len(types_to_try),
            start=start,
        )
        alloc = policy.size(req, ctx)
        if alloc is not None:
            _check_allocation(alloc, f"{who}/{t}")

    chosen = policy.select(
        requests,
        SchedulingContext(
            running_by_type={},
            max_concurrency=4,
            max_concurrency_per_type=2,
            telemetry=TelemetrySnapshot(),
            history=[],
            policy_cycles=1,
            campaign_name="tier1",
            budget_left={"cpu_hours": 10.0},
        ),
    )
    assert isinstance(chosen, list), f"{who}: select() returned {type(chosen).__name__}"
    given = {id(r) for r in requests}
    for req in chosen:
        assert id(req) in given, f"{who}: select() returned a request it was not given"


@pytest.mark.parametrize(
    "stage,compounds,expected_cpus",
    [
        ("fg", 1, 1.0),  # one set at a time
        ("cg", 6, 6.0),  # one per compound
        ("dock", 12, 8.0),  # clamped to the capacity it declares
        ("ml1", 1, 1.0),
    ],
)
def test_the_impeccable_policy_sizes_each_stage(stage, compounds, expected_cpus):
    """size() against the capacity the campaign declares, stage by stage.

    This is the call that raised AttributeError on every launch while the whole
    suite stayed green, so it is asserted on concrete numbers rather than only
    on not raising.
    """
    campaign = next(c for c in ALL if c.name == "impeccable_campaign")
    policy = _make_policy(campaign, "impeccable")
    request = LaunchRequest(
        workflow_type=stage,
        priority=LaunchPriority.NORMAL,
        enqueued_at=0.0,
        campaign_name="tier1",
        context={"compounds": list(range(compounds))},
    )
    start = Allocation(spending_limit={"cpu_hours": 1.0}, resources={"cpus": 1.0})
    ctx = SizingContext(
        proposal=Allocation(
            spending_limit=dict(start.spending_limit), resources=dict(start.resources)
        ),
        learned_cost={},
        remaining={"cpu_hours": 10.0},
        queued=1,
        start=start,
    )
    alloc = policy.size(request, ctx)
    _check_allocation(alloc, f"impeccable/{stage}")
    assert alloc.resources.get("cpus") == expected_cpus, (
        f"impeccable/{stage} with {compounds} compounds got "
        f"{alloc.resources.get('cpus')} CPUs, expected {expected_cpus}"
    )
