"""Launching workflows: futures, the command-line wrapper, sizing.

A mixin of _CampaignInstance (campaign.py), split out of it (M1); its
methods use the instance state that _CampaignInstance.__init__ sets up.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import time
import uuid
from typing import Any

from . import _asyncflow
from ._campaign_support import (
    _wants_context,
    _wants_flow,
    _wants_reporter,
    _WorkflowInstance,
    logger,
)
from .reporter import clean_report
from .scheduler import (
    SizingContext,
)
from .spec import ENV_NAME, WorkflowConfig, env_name_part
from .types import (
    Allocation,
    LaunchRequest,
)


class LaunchMixin:
    """Launching workflows: futures, the command-line wrapper, sizing."""

    def _make_future(
        self,
        wfc: WorkflowConfig,
        wf_id: str,
        context: dict | None = None,
        spending_limit: dict[str, float] | None = None,
        resources: dict[str, float] | None = None,
    ) -> asyncio.Future:
        # Every workflow runs as one AsyncFlow block: the block is CM's unit of
        # launch, cancellation (cancelling it cancels every task inside) and
        # accounting (tasks registered inside it are tagged with the block uid,
        # which _run_as_block maps to this workflow in _wf_tags).
        if wfc.block is not None:
            # Python workflow: the workflow function is the block body; its
            # compute steps are AsyncFlow tasks submitted from inside it.
            block_fn = wfc.block
            reporter = (
                self.spec.data_backend.make_reporter(wf_id) if _wants_reporter(block_fn) else None
            )
            # A Python workflow runs inside CM's process, so it gets what it needs
            # as arguments (never through the shared process environment):
            # the WorkflowReporter (bound to wf_id and the DataBackend),
            # flow= (the shared engine) and context= (LaunchRequest.context).
            call_args: tuple = ()
            call_kwargs: dict[str, Any] = {}
            if reporter is not None:
                call_kwargs["reporter"] = reporter
            if _wants_flow(block_fn):
                call_kwargs["flow"] = self._flow
            if _wants_context(block_fn):
                ctx = dict(context or {})
                if spending_limit:
                    ctx["spending_limit"] = dict(spending_limit)
                if resources:
                    ctx["resources"] = dict(resources)
                if self._sticky.get(wfc.name):
                    ctx["messages"] = dict(self._sticky[wfc.name])
                call_kwargs["context"] = ctx

            async def _body(*a, **kw):
                return await block_fn(*a, **kw)

            _body.__name__ = block_fn.__name__
            _body.__qualname__ = block_fn.__qualname__
            return self._run_as_block(_body, wf_id, call_args, call_kwargs)

        # Command-line workflow: a block containing one executable task that
        # runs launch_cmd through an inline wrapper script (bash -c).  The script
        # exports the CM variables into the program's own process; it is part of
        # the command line, so no file has to be visible on the node where the
        # task runs.  The task carries WorkflowConfig.task_description as its
        # resource request.
        command = self._wrap_cmd(
            wfc.launch_cmd, self._cmd_env(wfc, wf_id, context, spending_limit, resources)
        )
        task_description = dict(wfc.task_description)

        @self._flow.executable_task(capture_stdio=True)
        async def _run_cmd():
            return command

        async def _cmd_block():
            task = _run_cmd(task_description=task_description)
            try:
                return await task
            finally:
                # The program's own exit code (None if the backend reports none).
                code = getattr(task, "exit_code", None)
                if code is not None:
                    self._exit_codes[wf_id] = code

        _cmd_block.__name__ = f"cmd_{wfc.name}"
        _cmd_block.__qualname__ = _cmd_block.__name__
        return self._run_as_block(_cmd_block, wf_id, (), {})

    def _cmd_env(
        self,
        wfc: WorkflowConfig,
        wf_id: str,
        context: dict | None,
        spending_limit: dict[str, float] | None = None,
        resources: dict[str, float] | None = None,
    ) -> dict[str, str]:
        """Environment for a command-line workflow's process (wrapper script)."""
        env = {"CM_WORKFLOW_ID": wf_id, "CM_CAMPAIGN_ID": self.name, **wfc.env}
        # Per-instance context from LaunchRequest is surfaced as CM_CTX_{KEY};
        # keys come from controllers, so they are made into safe names.
        for k, v in (context or {}).items():
            env[f"CM_CTX_{env_name_part(k)}"] = str(v)
        # The run's spending limit, one variable per dimension.
        for k, v in (spending_limit or {}).items():
            env[f"CM_SPENDING_LIMIT_{env_name_part(k)}"] = repr(float(v))
        # The resources it may use at once, one variable per key.
        for k, v in (resources or {}).items():
            env[f"CM_RESOURCES_{env_name_part(k)}"] = repr(float(v))
        # The type's sticky message values ({name: payload}, JSON).
        if self._sticky.get(wfc.name):
            env["CM_MESSAGES"] = json.dumps(self._sticky[wfc.name])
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
            report = await backend.get_report(wf_id)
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
        call_args: tuple,
        call_kwargs: dict,
    ) -> asyncio.Future:
        """Register ``body`` as an AsyncFlow block for workflow ``wf_id`` and start it."""
        # _fut_box lets _block read its own future after registration
        # completes.  asyncflow sets block_fut.block["uid"] inside
        # async_wrapper (asynchronously), but that attribute is guaranteed to
        # be present by the time execute_block calls _block, because asyncflow's
        # execute_block reads block_fut.block["uid"] itself before calling it.
        _fut_box: list = [None]

        async def _block(*a, **kw):
            inst = self._active.get(wf_id)
            if inst is not None:
                inst.mark_block_started()
            f = _fut_box[0]
            if f is not None:
                block_uid = getattr(f, "block", {}).get("uid")
                if block_uid:
                    self._wf_tags[block_uid] = wf_id
                    logger.debug("[BLOCK-TAG] wf=%s block_uid=%s", wf_id, block_uid)
            try:
                return await body(*a, **kw)
            finally:
                await self._read_final_report(wf_id)

        _block.__name__ = body.__name__
        _block.__qualname__ = body.__qualname__
        registered = self._flow.block(_block)
        _fut_box[0] = registered(*call_args, workflow_id=wf_id, **call_kwargs)
        return _fut_box[0]

    @staticmethod
    def _wrap_cmd(launch_cmd: list[str], env: dict[str, str]) -> str:
        """Inline wrapper: ``bash -c 'export K=V; ...; exec launch_cmd'``.

        ``exec`` replaces the shell, so the program's exit code is the task's.
        Names are written unquoted, so each must be a shell variable name;
        values are quoted.
        """
        bad = [k for k in env if not ENV_NAME.fullmatch(str(k))]
        if bad:
            raise ValueError(f"not shell variable names: {bad}")
        lines = [f"export {k}={shlex.quote(str(v))}" for k, v in env.items()]
        lines.append("exec " + " ".join(shlex.quote(str(c)) for c in launch_cmd))
        return "bash -c " + shlex.quote("\n".join(lines))

    @staticmethod
    def _run_limit(wfc: WorkflowConfig, request: LaunchRequest) -> dict[str, float]:
        """The run's spending limit: the request's, else the workflow type's."""
        raw = request.spending_limit if request.spending_limit is not None else wfc.spending_limit
        limit: dict[str, float] = {}
        for k, v in (raw or {}).items():
            if k == "wall_hours" or v is None:  # run time is limited by max_wall_time_s
                continue
            if float(v) > 0:
                limit[k] = float(v)
        return limit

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
                spending_limit={
                    k: float(v) for k, v in (request.spending_limit or {}).items() if v is not None
                },
                resources={k: float(v) for k, v in own_res.items() if v is not None},
            ),
            start=Allocation(
                spending_limit={
                    k: float(v) for k, v in wfc.spending_limit.items() if v is not None
                },
                resources={k: float(v) for k, v in wfc.resources.items() if v is not None},
            ),
            raised=dict(self._type_raised.get(request.workflow_type, {})) if wfc.learn else {},
            raised_resources=(
                dict(self._type_raised_res.get(request.workflow_type, {})) if wfc.learn else {}
            ),
            allocations=self._allocation_history(),
            free=self._free_capacity(overcommit=True),
            capacity=dict(self.spec.budget.capacity),
            learn=wfc.learn,
        )
        alloc = self._policy.size(request, ctx)
        if alloc is None:
            return None
        # Keep positive amounts only; run time is limited by max_wall_time_s.
        alloc.spending_limit = {
            k: float(v)
            for k, v in alloc.spending_limit.items()
            if k != "wall_hours" and v is not None and float(v) > 0
        }
        alloc.resources = {
            k: float(v) for k, v in alloc.resources.items() if v is not None and float(v) > 0
        }
        return alloc

    def _gpu_index_for(self, resources: dict[str, float] | None) -> int | None:
        """The first device this workflow's tools should use, or None to leave it unpinned.

        The lowest device index no *running* GPU-holding workflow was given. `None` when this
        workflow asked for no GPU, when the campaign declares no GPU capacity, or when every
        device is already handed out -- in which case the callee's own round-robin is still a
        better answer than a collision this function invented.

        **Assignments are held in memory and are therefore LOST ACROSS A CHECKPOINT RESTORE**,
        after which a relaunched workflow may be given a device a restored one already holds.
        Said out loud rather than papered over: the failure mode is the time-sharing this
        exists to avoid, not a crash, and it degrades to exactly today's behaviour. Persisting
        it belongs with the rest of the instance record, which is a different change.
        """
        want = int((resources or {}).get("gpus", 0) or 0)
        total = int((self.spec.budget.capacity or {}).get("gpus", 0) or 0)
        if want <= 0 or total <= 0:
            return None
        taken = {self._wf_gpu[i] for i in self._active if i in self._wf_gpu}
        for index in range(total):
            if index not in taken:
                return index
        return None

    def _type_caps(self) -> dict[str, int]:
        """Per-type caps of workflow types that set WorkflowConfig.max_running (W1)."""
        return {w.name: w.max_running for w in self.spec.workflows if w.max_running is not None}

    def _free_capacity(self, overcommit: bool = False) -> dict[str, float]:
        """Capacity minus the resources running workflows were given (step 3).

        With ``overcommit``, while the nodes have room (L1), the capacity counts
        CampaignBudget.overcommit times.
        """
        f = self.spec.budget.overcommit if overcommit and self._room else 1.0
        free = {k: float(v) * f for k, v in self.spec.budget.capacity.items()}
        for inst in self._active.values():
            for k, v in inst.resources.items():
                free[k] = free.get(k, 0.0) - float(v)
        return free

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
        # **WHICH DEVICE, not just how many** (asteer row 192 shape A). The grant said
        # `gpus: 1` and nothing said *which*, so the callee picked `lineage % gpus_per_node`
        # from its own lineage numbering -- and every inner campaign numbers its lineages from
        # 0, so all seven `md_label` records across three jobs and three nodes read
        # `cuda_visible_devices: "0"` while the other three devices idled. Measured: two
        # concurrent labels on device 0 cost **1287.7 / 1309.1 s against 518.8-718.8 s
        # serial, 2.13x**, and a design tool collided the same way (`boltz_predict` 93.9 and
        # 97.1 s against 71.3-73.5 s with a device to itself).
        #
        # **This is AuCaM's call because AuCaM is the only one that knows what else is
        # holding a device.** It goes in the CONTEXT and not in `resources`: resource keys are
        # validated against `RESOURCE_KEYS` and are what the campaign is CHARGED for, and a
        # device identity is neither a quantity nor a cost.
        context = request.context
        device = self._gpu_index_for(resources)
        if device is not None:
            context = dict(context or {})
            context["gpu_index"] = device
            self._wf_gpu[wf_id] = device
        future = self._make_future(wfc, wf_id, context, limit, resources)
        inst = _WorkflowInstance(
            wf_id=wf_id,
            workflow_type=request.workflow_type,
            future=future,
            started_at=time.time(),
            request=request,
            spending_limit=limit,
            resources=resources,
        )
        # Its program may sit in the backend's queue after the block has
        # submitted it, so the run clock starts at the launch and its first
        # task event or report corrects it (B7).
        inst.awaits_real_start = wfc.launch_cmd is not None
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
            "TaskStarted",
            task_id=wf_id,
            workflow_id=wf_id,
            attributes={"aucam.campaign": self.name, "aucam.wf_type": request.workflow_type},
        )

        future.add_done_callback(lambda f, i=inst: self._on_done(f, i))
