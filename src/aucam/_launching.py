"""Launching workflows: AsyncFlow blocks and sizing.

A mixin of _CampaignInstance (campaign.py), split out of it; its
methods use the instance state that _CampaignInstance.__init__ sets up.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
import uuid
import weakref
from typing import Any

from . import _asyncflow
from ._campaign_support import (
    _charge_rate,
    _wants_context,
    _wants_reporter,
    _WorkflowInstance,
    logger,
)
from .reporter import clean_report
from .scheduler import (
    SchedulingContext,
    SchedulingPolicy,
    SizingContext,
)
from .spec import WorkflowConfig, env_name_part
from .types import (
    Allocation,
    LaunchRequest,
)


class LaunchMixin:
    """Launching workflows: AsyncFlow blocks and sizing."""

    def _make_future(
        self,
        wfc: WorkflowConfig,
        wf_id: str,
        context: dict | None = None,
        spending_limit: dict[str, float] | None = None,
        resources: dict[str, float] | None = None,
        charge_rate: dict[str, float] | None = None,
    ) -> asyncio.Future:
        # Every workflow runs as one AsyncFlow block: the block is CM's unit of
        # launch, cancellation (cancelling it cancels every task inside) and
        # accounting (tasks registered inside it are tagged with the block uid,
        # which _run_as_block maps to this workflow in _wf_tags).
        workflow_fn = wfc.workflow
        # The workflow runs inside CM's process, so it gets what it needs as
        # arguments: flow= (the engine), reporter= (a WorkflowReporter bound to
        # wf_id and the DataBackend) and context= (LaunchRequest.context plus
        # what AuCaM adds), the last two if its function declares them.
        call_kwargs: dict[str, Any] = {"flow": self._flow}
        if _wants_reporter(workflow_fn):
            call_kwargs["reporter"] = self.spec.data_backend.make_reporter(wf_id)
        if _wants_context(workflow_fn):
            ctx = dict(context or {})
            # Which instance this is. A block that launches a nested
            # campaign needs it to tell two instances of one workflow type
            # apart: they are two independent samples, not the same draw
            # twice, and anything the block seeds from its spec alone is
            # identical across every instance we launch.
            ctx["workflow_id"] = wf_id
            if spending_limit:
                ctx["spending_limit"] = dict(spending_limit)
            if resources:
                ctx["resources"] = dict(resources)
            # The rate AuCaM will actually charge this run by, declared or
            # derived from its resources.  A workflow that limits or reports
            # its own spending must use the same number, or it stops at a
            # different point than AuCaM charges it to.
            if charge_rate:
                ctx["cost_rate"] = dict(charge_rate)
            ctx["cm_env"] = self._cm_env(wf_id, spending_limit, resources, charge_rate)
            call_kwargs["context"] = ctx

        async def _body(**kw):
            return await workflow_fn(**kw)

        _body.__name__ = getattr(workflow_fn, "__name__", wfc.name)
        _body.__qualname__ = getattr(workflow_fn, "__qualname__", wfc.name)
        return self._run_as_block(_body, wf_id, call_kwargs)

    def _cm_env(
        self,
        wf_id: str,
        spending_limit: dict[str, float] | None = None,
        resources: dict[str, float] | None = None,
        charge_rate: dict[str, float] | None = None,
    ) -> dict[str, str]:
        """The variables a program needs to report as this workflow (aucam-report).

        Passed as ``context["cm_env"]``; a block that runs a program puts them
        into the program's environment.
        """
        env = {"CM_WORKFLOW_ID": wf_id, "CM_CAMPAIGN_ID": self.name}
        # The run's spending limit, one variable per dimension.
        for k, v in (spending_limit or {}).items():
            env[f"CM_SPENDING_LIMIT_{env_name_part(k)}"] = repr(float(v))
        # The resources it may use at once, one variable per key.
        for k, v in (resources or {}).items():
            env[f"CM_RESOURCES_{env_name_part(k)}"] = repr(float(v))
        # The rate it is charged at, one variable per budget dimension.
        for k, v in (charge_rate or {}).items():
            env[f"CM_COST_RATE_{env_name_part(k)}"] = repr(float(v))
        ep = self.spec.data_backend.endpoint() if self.spec.data_backend is not None else None
        if ep is not None:
            env["CM_DATA_ENDPOINT"] = ep
            # Tell aucam_client which backend protocol to use.
            backend_name = type(self.spec.data_backend).__name__
            if "Redis" in backend_name:
                env["CM_DATA_BACKEND"] = "redis"
            elif "Dragon" in backend_name:
                env["CM_DATA_BACKEND"] = "dragon"
        return env

    async def _read_final_report(self, wf_id: str) -> None:
        """Read a workflow's last report when its block ends.

        Remote backends (Redis, Dragon) have no synchronous read, so without
        this the WorkflowResult would carry the report CM read in the last
        policy cycle and miss a final emit().
        """
        backend = self.spec.data_backend
        if backend is None or hasattr(backend, "sync_get_report"):
            return
        try:
            report = await self._ask_backend(backend.get_report, wf_id)
        except Exception:
            logger.debug("[CM] final get_report(%s) failed", wf_id, exc_info=True)
            return
        inst = self._active.get(wf_id)
        if report is not None and inst is not None:
            problems: list[str] = []
            inst.last_report = clean_report(report, problems)
            self._note_report_problems(inst, problems)

    def _run_as_block(
        self,
        body: Any,
        wf_id: str,
        call_kwargs: dict,
    ) -> asyncio.Future:
        """Register ``body`` as an AsyncFlow block for workflow ``wf_id`` and start it."""
        # _fut_box lets _block read its own future after registration
        # completes: by then the engine has given it its tag (unit_tag()).
        _fut_box: list = [None]
        # The engine keeps every block it was given until it shuts down, and may
        # run more campaigns: a block must not keep this one in memory.
        campaign = weakref.ref(self)

        async def _block(*a, **kw):
            cm = campaign()
            inst = cm._active.get(wf_id) if cm is not None else None
            if inst is not None:
                inst.mark_block_started()
            f = _fut_box[0]
            if f is not None and cm is not None:
                block_uid = _asyncflow.unit_tag(f)
                if block_uid:
                    cm._wf_tags[block_uid] = wf_id
                    logger.debug("[BLOCK-TAG] wf=%s block_uid=%s", wf_id, block_uid)
            try:
                return await body(*a, **kw)
            finally:
                if cm is not None:
                    await cm._read_final_report(wf_id)

        _block.__name__ = body.__name__
        _block.__qualname__ = body.__qualname__
        _fut_box[0] = _asyncflow.start_unit(self._flow, _block, wf_id, call_kwargs)
        return _fut_box[0]

    @staticmethod
    def _usable_limit(raw: dict[str, float] | None) -> dict[str, float]:
        """The amounts in ``raw`` that can limit a run: those above 0.

        Run time (wall_hours) is limited by max_wall_time_s.
        """
        return {
            k: float(v)
            for k, v in (raw or {}).items()
            if k != "wall_hours" and v is not None and float(v) > 0
        }

    def _run_limit(self, wfc: WorkflowConfig, request: LaunchRequest) -> dict[str, float]:
        """The run's spending limit: the request's, else the workflow type's."""
        return self._usable_limit(request.spending_limit) or self._usable_limit(wfc.spending_limit)

    def _warn_unusable_limit(self, request: LaunchRequest) -> None:
        """Say once per type that an amount in a request cannot limit a run."""
        usable = self._usable_limit(request.spending_limit)
        bad = {
            k: v
            for k, v in (request.spending_limit or {}).items()
            if k != "wall_hours" and v is not None and k not in usable
        }
        if bad and request.workflow_type not in self._limit_warned:
            self._limit_warned.add(request.workflow_type)
            logger.warning(
                "[CM] %s: a launch request for %r has spending_limit %s; an amount must be "
                "above 0, so what AuCaM gives this type applies instead",
                self.name,
                request.workflow_type,
                bad,
            )

    def _proposal(self, wfc: WorkflowConfig, request: LaunchRequest) -> Allocation:
        """The request's own amounts, else the workflow type's defaults."""
        raw_res = request.resources if request.resources is not None else wfc.resources
        return Allocation(
            spending_limit=self._run_limit(wfc, request),
            resources={k: float(v) for k, v in (raw_res or {}).items() if v is not None},
        )

    def _size(self, request: LaunchRequest) -> Allocation | None:
        """Ask the scheduling policy what this run gets (None: drop the request)."""
        wfc = self._wf_config(request.workflow_type)
        stats = self._type_cost_stats.get(request.workflow_type, {})
        n_min = self.spec.min_cost_samples
        learned = {k: s["mean"] for k, s in stats.items() if s["n"] >= n_min}
        rstats = self._type_resource_stats.get(request.workflow_type, {})
        burn = self._allocator.campaign_view(self.name)["burn"]
        own_res = request.resources or {}
        if not wfc.learn:  # fixed amount: nothing learned or raised applies
            learned, rstats = {}, {}
        ctx = SizingContext(
            proposal=self._proposal(wfc, request),
            learned_cost=learned,
            remaining={k: v["remaining"] for k, v in burn.items()},
            queued=len(self._queue) + 1,
            learned_resources={k: s["mean"] for k, s in rstats.items() if s["n"] >= n_min},
            by_type=self._by_type(),
            requested=Allocation(
                spending_limit=self._usable_limit(request.spending_limit),
                resources={k: float(v) for k, v in own_res.items() if v is not None},
            ),
            start=Allocation(
                spending_limit={
                    k: float(v) for k, v in wfc.spending_limit.items() if v is not None
                },
                resources={k: float(v) for k, v in wfc.resources.items() if v is not None},
            ),
            raised=dict(self._type_raised.get(request.workflow_type, {})) if wfc.learn else {},
            allocations=self._allocation_history(),
            learn=wfc.learn,
        )
        try:
            sized = self._read_allocation(self._policy.size(request, ctx))
        except Exception:
            self._policy_failed("size")
            sized = self._read_allocation(SchedulingPolicy().size(request, ctx))
        if sized is None:
            return None
        named_limit, resources = sized
        self._note_full_growth(request, ctx, resources)
        # Keep positive amounts only; run time is limited by max_wall_time_s.
        # Where the policy named none, the default sizing decides: without a
        # limit nothing would be held against the campaign for the run, and
        # nothing would stop it.  Below that, the type's starting value, for a
        # type that has learned a cost of 0.  ``remaining`` is left out so that it always
        # answers; whether the result fits is checked by the caller.
        default = SchedulingPolicy().size(request, dataclasses.replace(ctx, remaining={}))
        spending_limit = {
            **self._usable_limit(wfc.spending_limit),
            **self._usable_limit(default.spending_limit if default else {}),
            **named_limit,
        }
        # What a type has learned can be below its budget_floor, because its runs
        # cost less than the floor says a run needs.  The floor then sets the
        # limit: dropped, the type could never run again.  An amount the request
        # names is the controller's own, and is not raised.
        for key, floor in wfc.budget_floor.items():
            if key not in learned or key in ctx.requested.spending_limit:
                continue
            if spending_limit.get(key, 0.0) < floor:
                if key in ctx.remaining and floor > ctx.remaining[key] + 1e-12:
                    return None
                spending_limit[key] = float(floor)
        return Allocation(spending_limit=spending_limit, resources=resources)

    def _note_full_growth(
        self, request: LaunchRequest, ctx: SizingContext, given: dict[str, float]
    ) -> None:
        """Say once per type that its learned CPUs or GPUs are held at max_growth."""
        wf_type = request.workflow_type
        growth = getattr(self._policy, "max_growth", SchedulingPolicy.max_growth)
        for key, peak in ctx.learned_resources.items():
            start = ctx.start.resources.get(key) if ctx.start else None
            if not start or key in (request.resources or {}) or wf_type in self._growth_warned:
                continue
            wanted = peak * (1.0 + getattr(self._policy, "size_margin", 0.0))
            if start < given.get(key, 0.0) == growth * start < wanted:
                self._growth_warned.add(wf_type)
                logger.warning(
                    "[CM] %s: workflows of type %r get %g %s, %g times the %g the type "
                    "declares, and learning gives them no more (the scheduling policy's "
                    "max_growth). Declare more in resources if they need it, or set learn=False "
                    "to keep the declared amount.",
                    self.name,
                    wf_type,
                    given[key],
                    key,
                    growth,
                    start,
                )

    def _read_allocation(
        self, alloc: Allocation | None
    ) -> tuple[dict[str, float], dict[str, float]] | None:
        """The usable limit and resources in what size() returned; None: drop the request."""
        if alloc is None:
            return None
        if not isinstance(alloc, Allocation):
            raise TypeError(f"size() returned {type(alloc).__name__}, not Allocation")
        return self._usable_limit(alloc.spending_limit), {
            k: float(v)
            for k, v in (alloc.resources or {}).items()
            if v is not None and float(v) > 0
        }

    def _select(self, pending: list[LaunchRequest], ctx: SchedulingContext) -> list[LaunchRequest]:
        """What the scheduling policy starts next; if it fails, the queue's order decides.

        Only requests of ``pending``, each once: another would launch without
        having been asked for, and one of an unknown type would end the campaign.
        """
        queued = {id(req) for req in pending}
        try:
            selected = list(self._policy.select(list(pending), ctx) or [])
            for req in selected:
                if not isinstance(req, LaunchRequest):
                    raise TypeError(f"select() returned {type(req).__name__}, not LaunchRequest")
                if id(req) not in queued:
                    raise ValueError(
                        f"select() returned a request for {req.workflow_type!r} that is not one "
                        "of the candidates it was given"
                    )
            return list({id(req): req for req in selected}.values())
        except Exception:
            self._policy_failed("select")
            return SchedulingPolicy().select(pending, ctx)

    def _policy_failed(self, method: str) -> None:
        """Count and log an exception in the scheduling policy (call from ``except``).

        It is asked again for every free slot, so most repeats are not logged.
        """
        name = f"policy.{method}"
        n = self._hook_errors[name] = self._hook_errors.get(name, 0) + 1
        if n <= 3 or n % 100 == 0:
            logger.error(
                "[CM] %s: the scheduling policy's %s() failed (%d so far) — %s",
                self.name,
                method,
                n,
                "requests start in queue order"
                if method == "select"
                else "the default sizing decides",
                exc_info=n <= 3,
            )

    def _type_caps(self) -> dict[str, int]:
        """Per-type caps of workflow types that set WorkflowConfig.max_running."""
        return {
            w.name: w.max_running for w in self._workflows.values() if w.max_running is not None
        }

    def _held_estimate(self, request: LaunchRequest, limit: dict[str, float]) -> dict[str, float]:
        """What a workflow is held at against the campaign while it runs.

        Its own spending limit (it can never spend more); in a dimension the
        limit does not name, the learned cost of its type.
        """
        return {**self._learned_cost(request.workflow_type), **limit}

    def _launch(self, request: LaunchRequest, alloc: Allocation | None = None) -> None:
        wfc = self._wf_config(request.workflow_type)
        wf_id = f"{self.name}.{request.workflow_type}.{uuid.uuid4().hex[:8]}"
        if alloc is None:
            alloc = self._proposal(wfc, request)
        limit, resources = alloc.spending_limit, alloc.resources

        logger.info(
            f"[SCHEDULER-{self.name}] LAUNCH {request.workflow_type} "
            f"id={wf_id} requester={request.requester}"
            + (f" spending_limit={limit}" if limit else "")
            + (f" resources={resources}" if resources else "")
        )

        self._wf_tags[wf_id] = wf_id
        events_from = len(_asyncflow.event_log(self._telemetry))
        charge_rate = _charge_rate(resources, wfc.cost_rate)
        future = self._make_future(wfc, wf_id, request.context, limit, resources, charge_rate)
        inst = _WorkflowInstance(
            wf_id=wf_id,
            workflow_type=request.workflow_type,
            future=future,
            started_at=time.time(),
            request=request,
            spending_limit=limit,
            resources=resources,
            cost_rate=wfc.cost_rate,
        )
        # Its tasks may sit in the backend's queue after the block has started,
        # so for a type that limits that wait the run clock starts at the
        # launch and its first task event or report corrects it.
        inst.awaits_real_start = wfc.max_start_wait_s is not None
        inst.events_from = events_from
        self._active[wf_id] = inst
        # A workflow holds its spending limit against the campaign's (like a
        # reservation): it can never spend more.
        in_flight_est = self._held_estimate(request, limit)
        self._estimates[wf_id] = in_flight_est
        self._allocator.set_in_flight(self.name, wf_id, in_flight_est)
        self._instances_run += 1

        _asyncflow.emit(
            self._flow,
            self._telemetry,
            _asyncflow.TASK_STARTED,
            task_id=wf_id,
            workflow_id=wf_id,
            attributes={"aucam.campaign": self.name, "aucam.wf_type": request.workflow_type},
        )

        future.add_done_callback(lambda f, i=inst: self._on_done(f, i))
