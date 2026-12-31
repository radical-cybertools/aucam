"""Every policy follows the controller's priorities, and chooses among equals."""

from __future__ import annotations

import asyncio
import time

import pytest

from aucam import (
    BanditSchedulingPolicy,
    CampaignBudget,
    CampaignCheckpoint,
    CampaignController,
    CampaignSpec,
    FIFOSchedulingPolicy,
    LaunchPriority,
    LaunchRequest,
    PolicyResult,
    RankingSchedulingPolicy,
    TelemetrySnapshot,
    WorkflowConfig,
    WorkflowReporter,
    WorkflowResult,
    checkpoint_path,
    write_checkpoint,
)
from aucam import campaign as campaign_mod
from aucam.checkpoint import ActiveWorkflowRecord, QueuedRequestRecord
from aucam.scheduler import SchedulingContext
from tests.engine import run_campaign

LOW, NORMAL, HIGH = LaunchPriority.LOW, LaunchPriority.NORMAL, LaunchPriority.HIGH


def _ctx(slots: int, per_type: int = 9, **running: int) -> SchedulingContext:
    return SchedulingContext(
        running_by_type=running,
        max_concurrency=slots + sum(running.values()),
        max_concurrency_per_type=per_type,
        telemetry=TelemetrySnapshot(),
        history=[],
        policy_cycles=1,
        campaign_name="c",
    )


def _trained() -> BanditSchedulingPolicy:
    """A bandit that has seen "good" succeed and "bad" fail."""
    policy = BanditSchedulingPolicy()
    for wf_type, rc in [("good", 0), ("bad", 1)] * 5:
        policy.on_outcome(LaunchRequest.make(wf_type), WorkflowResult("id", wf_type, rc, 1.0))
    return policy


def _picks(policy, ctx, *requests) -> list[tuple[str, str]]:
    chosen = policy.select([LaunchRequest.make(t, p) for t, p in requests], ctx)
    return [(r.workflow_type, r.priority.value) for r in chosen]


def test_priority_comes_before_what_the_bandit_learned() -> None:
    picks = _picks(_trained(), _ctx(3), ("good", LOW), ("good", NORMAL), ("bad", HIGH))
    assert picks == [("bad", "HIGH"), ("good", "NORMAL"), ("good", "LOW")]


def test_priority_comes_before_trying_a_new_type() -> None:
    assert _picks(_trained(), _ctx(1), ("new", LOW), ("bad", NORMAL)) == [("bad", "NORMAL")]


@pytest.mark.parametrize("priority", [LOW, NORMAL, HIGH])
def test_among_equal_priorities_the_bandit_decides(priority) -> None:
    picks = _picks(_trained(), _ctx(1), ("bad", priority), ("good", priority))
    assert [t for t, _ in picks] == ["good"]


def test_a_lower_priority_takes_a_slot_a_higher_one_cannot_use() -> None:
    # "good" is at its limit of one.
    picks = _picks(_trained(), _ctx(1, per_type=1, good=1), ("good", HIGH), ("bad", LOW))
    assert picks == [("bad", "LOW")]


def test_a_ranking_applies_among_equal_priorities() -> None:
    # The base of LLMSchedulingPolicy and ADRSchedulingPolicy.
    policy = RankingSchedulingPolicy()
    policy.set_ranking(["first", "second"], None, cycle=1)
    picks = _picks(
        policy, _ctx(4), ("first", LOW), ("second", NORMAL), ("first", NORMAL), ("other", HIGH)
    )
    assert picks == [("other", "HIGH"), ("first", "NORMAL"), ("second", "NORMAL"), ("first", "LOW")]


class _Once(CampaignController):
    """Queues the given requests in the first cycle."""

    def __init__(self, *requests: LaunchRequest) -> None:
        super().__init__()
        self.requests = list(requests)

    def decide(self, obs: dict) -> PolicyResult:
        requests, self.requests = self.requests, []
        return PolicyResult(launch_requests=requests)


def _order(*requests: LaunchRequest, policy=None, launch=True, **kw) -> list[str]:
    """The types in the order they start, one at a time."""
    order: list[str] = []

    def body(name: str):
        async def workflow(flow, reporter) -> None:
            order.append(name)
            await reporter.emit(score=1.0)

        return workflow

    spec = CampaignSpec(
        name="order",
        budget=CampaignBudget(max_concurrent_workflows=1, max_concurrency_per_workflow=1),
        controller=_Once(*requests if launch else ()),
        workflows=[
            WorkflowConfig(
                name=name,
                workflow=body(name),
                launch_on_start=False,
                spending_limit={"cpu_hours": 1.0},
                resources={"cpus": 1},
            )
            for name in dict.fromkeys(r.workflow_type for r in requests)
        ],
        scheduling_policy=policy,
        policy_interval_s=0.05,
        idle_exit_s=0.3,
        **kw,
    )
    asyncio.run(asyncio.wait_for(run_campaign(spec), timeout=30))
    return order


def _ranked() -> RankingSchedulingPolicy:
    policy = RankingSchedulingPolicy(max_age_cycles=10**6)
    policy.set_ranking(["analysis", "sim", "urgent"], None, cycle=0)
    return policy


@pytest.mark.parametrize("policy", [BanditSchedulingPolicy, FIFOSchedulingPolicy, _ranked])
def test_a_campaign_runs_in_the_controllers_order(policy) -> None:
    requests = [
        LaunchRequest.make(t, p)
        for t, p in [("analysis", LOW), ("sim", NORMAL), ("urgent", HIGH)] * 3
    ]
    assert _order(*requests, policy=policy()) == ["urgent"] * 3 + ["sim"] * 3 + ["analysis"] * 3


def test_waiting_does_not_bring_forward_what_the_bandit_avoids() -> None:
    old = LaunchRequest.make("bad")
    old.enqueued_at -= 3600  # it has aged to HIGH in the queue
    assert _order(old, LaunchRequest.make("good"), policy=_trained()) == ["good", "bad"]


# ── over a restart ───────────────────────────────────────────────────────────


def _restart(tmp_path, *, queue=(), active=(), policy=None) -> list[str]:
    """The order in which a restarted campaign runs what its checkpoint holds."""
    now = time.time()
    write_checkpoint(
        checkpoint_path(str(tmp_path), "order"),
        CampaignCheckpoint(
            campaign_name="order",
            queue=[QueuedRequestRecord(t, p, now, {}, "test") for t, p in queue],
            active=[
                ActiveWorkflowRecord(
                    wf_id=f"order.{t}.1",
                    workflow_type=t,
                    started_at=now - 5,
                    request=QueuedRequestRecord(t, p, now - 10, {}, "test"),
                )
                for t, p in active
            ],
        ),
    )
    types = [LaunchRequest.make(t) for t, _ in [*queue, *active]]
    return _order(*types, launch=False, policy=policy, checkpoint_dir=str(tmp_path))


def test_an_interrupted_workflow_keeps_its_priority(tmp_path) -> None:
    order = _restart(
        tmp_path,
        queue=[("sim", "NORMAL"), ("urgent", "HIGH")],
        active=[("analysis", "LOW"), ("now", "CRITICAL")],
    )
    assert order == ["now", "urgent", "sim", "analysis"]


# ── keeping a slot for a request that has waited on budget ───────────────────
#
# This used to be "large workflows among small ones": a workflow needing more
# CPUs than were free could wait forever behind small ones that fitted.  AuCaM
# no longer tracks free CPUs, and the scheduler sizes a request down to whatever
# budget is left rather than refusing it, so that specific starvation does not
# arise any more.  What reserve_after_s does now is narrower and about AuCaM's
# own queue: of the requests that have gone unlaunched because the budget did
# not stretch, the highest in priority is kept a slot, and lower-priority
# requests are held until it goes.


def _reserving_instance(reserve_after_s, **budget):
    inst = campaign_mod._CampaignInstance.__new__(campaign_mod._CampaignInstance)
    inst.spec = type("Spec", (), {})()
    inst.spec.reserve_after_s = reserve_after_s
    inst.spec.budget = CampaignBudget(
        max_concurrent_workflows=4, max_concurrency_per_workflow=2, **budget
    )
    inst._no_room_since = {}
    return inst


def _waited(inst, *requests, ago: float = 5.0):
    """Mark each request as having gone unlaunched since `ago` seconds back."""
    for r in requests:
        inst._no_room_since[id(r)] = time.monotonic() - ago


def test_no_slot_is_kept_without_the_setting() -> None:
    inst = _reserving_instance(None)
    reqs = [LaunchRequest.make("a", LOW), LaunchRequest.make("b", HIGH)]
    _waited(inst, *reqs)
    assert inst._reservation(reqs, {}, {}) is None


def test_the_slot_goes_to_the_highest_priority_that_waited() -> None:
    inst = _reserving_instance(1.0)
    low, high = LaunchRequest.make("a", LOW), LaunchRequest.make("b", HIGH)
    _waited(inst, low, high)
    assert inst._reservation([low, high], {}, {}) is high


def test_a_request_that_has_not_waited_long_enough_is_passed_over() -> None:
    inst = _reserving_instance(10.0)
    high = LaunchRequest.make("b", HIGH)
    _waited(inst, high, ago=1.0)
    assert inst._reservation([high], {}, {}) is None


def test_nothing_is_kept_for_a_type_already_at_its_limit() -> None:
    """It could not start anyway, so holding a slot would only idle the campaign."""
    inst = _reserving_instance(1.0)
    high, low = LaunchRequest.make("b", HIGH), LaunchRequest.make("a", LOW)
    _waited(inst, high, low)
    assert inst._reservation([high, low], {"b": 2}, {}) is low


def test_a_request_that_left_the_queue_is_forgotten() -> None:
    inst = _reserving_instance(1.0)
    gone, stays = LaunchRequest.make("a", HIGH), LaunchRequest.make("b", LOW)
    _waited(inst, gone, stays)
    assert inst._reservation([stays], {}, {}) is stays
    assert id(gone) not in inst._no_room_since


def test_a_lower_priority_request_is_held_while_a_slot_is_kept(monkeypatch):
    """The hold itself, not just the choice of what to hold it for.

    `_reservation` picking a request is one thing; `_try` then refusing to
    launch anything of lower priority is the part that has teeth, and it had no
    coverage at all.  Forcing a reservation keeps this deterministic rather than
    depending on a budget race.
    """
    ran: list[str] = []

    async def work(flow, reporter: WorkflowReporter) -> None:
        ran.append("w")
        await reporter.emit(score=1.0, metrics={"cpu_hours": 0.001})

    async def busy(flow) -> None:
        await asyncio.sleep(30.0)

    class Ask(CampaignController):
        rounds = 0

        def decide(self, obs: dict) -> PolicyResult:
            self.rounds += 1
            if self.rounds > 40:
                return PolicyResult(terminate=True)
            if self.rounds == 1:
                return PolicyResult(
                    launch_requests=[LaunchRequest.make("w", LOW) for _ in range(4)]
                )
            return PolicyResult()

    def _spec() -> CampaignSpec:
        return CampaignSpec(
            name="held",
            budget=CampaignBudget(
                max_concurrent_workflows=2,
                max_concurrency_per_workflow=2,
                spending={"cpu_hours": 1.0},
            ),
            controller=Ask(),
            workflows=[
                WorkflowConfig(
                    name="w",
                    workflow=work,
                    launch_on_start=False,
                    spending_limit={"cpu_hours": 0.01},
                    cost_rate={"cpu_hours": 1.0},
                ),
                # Runs throughout: a slot is kept only while something runs that
                # can give budget back (tests/test_sixth_scan.py has the rest).
                WorkflowConfig(
                    name="busy",
                    workflow=busy,
                    spending_limit={"cpu_hours": 0.1},
                    cost_rate={"cpu_hours": 1.0},
                ),
            ],
            policy_interval_s=0.02,
            reserve_after_s=0.0,
            idle_exit_s=0.5,
        )

    # A slot kept for a HIGH request no controller ever queues: every LOW
    # request is of lower priority, so none may start.
    keep = LaunchRequest.make("other", HIGH)
    monkeypatch.setattr(
        campaign_mod._CampaignInstance,
        "_reservation",
        lambda self, q, c, caps: keep if self._active else None,
    )
    out = asyncio.run(asyncio.wait_for(run_campaign(_spec()), timeout=30))
    assert ran == [], "a LOW request launched while a slot was kept for a HIGH one"
    assert out.completed.get("w", 0) == 0

    # Same campaign, nothing reserved: they run.
    ran.clear()
    monkeypatch.setattr(
        campaign_mod._CampaignInstance, "_reservation", lambda self, q, c, caps: None
    )
    out = asyncio.run(asyncio.wait_for(run_campaign(_spec()), timeout=30))
    assert out.completed.get("w") == 4
