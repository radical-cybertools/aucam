"""Checkpoints, restore, and adopting workflows that outlived a restart.

A mixin of _CampaignInstance (campaign.py), split out of it (M1); its
methods use the instance state that _CampaignInstance.__init__ sets up.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from typing import Any

from ._campaign_support import (
    _as_finite_float,
    _jsonable,
    _request_from_record,
    _request_record,
    _WorkflowInstance,
    logger,
)
from .checkpoint import (
    ActiveWorkflowRecord,
    CampaignCheckpoint,
    checkpoint_path,
    known_fields,
    write_checkpoint,
)
from .controller import Goal
from .types import (
    AllocationRecord,
    LaunchPriority,
    LaunchRequest,
)


class CheckpointMixin:
    """Checkpoints, restore, and adopting workflows that outlived a restart."""

    def _build_checkpoint(self) -> CampaignCheckpoint:
        """Snapshot current mutable state into a serializable checkpoint."""
        now = time.time()
        queue_records = [_request_record(req, pri) for req, pri in self._queue.entries()]
        active_records = [
            ActiveWorkflowRecord(
                wf_id=inst.wf_id,
                workflow_type=inst.workflow_type,
                started_at=inst.started_at,
                request=_request_record(inst.request),
                spending_limit=dict(inst.spending_limit),
                resources=dict(inst.resources),
                spent_so_far=self._spent_so_far(inst, now, self._spend_keys(inst)),
            )
            for inst in self._active.values()
        ]
        return CampaignCheckpoint(
            campaign_name=self.name,
            queue=queue_records,
            active=active_records,
            paused_wf_ids=[],  # populated by caller when needed
            dep_satisfied=list(self._dep_satisfied),
            dep_triggered=[list(k) for k in self._dep_triggered],
            dep_pending=[_request_record(r) for reqs in self._dep_pending.values() for r in reqs],
            spent=self._allocator.spent(self.name),
            instances_run=self._instances_run,
            completed=self._completed,
            cancelled=self._cancelled,
            failed=self._failed,
            stale_cancels=self._stale_cancels,
            walltime_cancels=self._walltime_cancels,
            budget_cancels=self._budget_cancels,
            resource_cancels=self._resource_cancels,
            unfit_dropped=self._unfit_dropped,
            controller_errors=self._controller_errors,
            policy_cancels=self._policy_cancels,
            policy_cycles=self._policy_cycles,
            type_cost_stats=self._type_cost_stats,
            type_resource_stats=self._type_resource_stats,
            type_totals=self._type_totals,
            type_raised={"spending": self._type_raised, "resources": self._type_raised_res},
            allocations=[dataclasses.asdict(r) for r in self._allocations],
            pending_credit=dict(self._pending_credit),
            goals=[dataclasses.asdict(g) for g in self._goals],
            sticky_messages={t: dict(v) for t, v in self._sticky.items()},
            metric_range={k: list(v) for k, v in self._metric_range.items()},
            metric_range_by_type={
                t: {k: list(v) for k, v in ranges.items()}
                for t, ranges in self._metric_range_by_type.items()
            },
            goal_hits=dict(self._goal_hits),
            policy_state=_jsonable(self._policy.state(), "scheduling policy"),
            controller_state=_jsonable(
                getattr(self.spec.controller, "state", lambda: None)(), "controller"
            ),
        )

    def _checkpoint_path(self):
        if self.spec.checkpoint_dir is None:
            return None
        return checkpoint_path(self.spec.checkpoint_dir, self.name)

    def _save_checkpoint(self, finished: bool = False) -> None:
        path = self._checkpoint_path()
        if path is None:
            return
        self._ckpt_seq += 1
        ckpt = self._build_checkpoint()
        if finished:
            ckpt.finished = True
            ckpt.exit_reason = self._exit_reason
        self._write_ckpt(self._ckpt_seq, path, ckpt)

    def _write_ckpt(self, seq: int, path: Any, ckpt: CampaignCheckpoint | str) -> None:
        """Write a checkpoint unless a newer one is already on disk.

        Policy-cycle checkpoints are written in a thread; one can finish after a
        later write (e.g. the final one at shutdown) and must not replace it.
        """
        with self._ckpt_lock:
            if seq <= self._ckpt_written:
                return
            write_checkpoint(path, ckpt)
            self._ckpt_written = seq

    def _restore_learned(self, ckpt: CampaignCheckpoint) -> None:
        """Only what was learned: per-type costs and resource use, the sticky
        message values, and the scheduling policy's state (B3) — for a new run
        after a finished one."""
        self._type_cost_stats = {k: dict(v) for k, v in ckpt.type_cost_stats.items()}
        self._type_resource_stats = {k: dict(v) for k, v in ckpt.type_resource_stats.items()}
        # OURS, and placed here deliberately at the 2026-12-09 merge. A sticky
        # message announces a PROMOTED MODEL as (model_id, version) and never a
        # path, so it is knowledge about the last run, not queue or counter
        # state -- which makes `learn_from_last_run` exactly the right gate for
        # it. Before the merge a finished run's sticky values came back
        # UNCONDITIONALLY, because `_restore_from_checkpoint` ran either way;
        # upstream now starts a finished run fresh, so without this line a
        # related next run would lose the promotion it was told about.
        self._sticky = {t: dict(v) for t, v in (ckpt.sticky_messages or {}).items()}
        if ckpt.policy_state is not None and hasattr(self._policy, "restore"):
            try:
                self._policy.restore(ckpt.policy_state)
            except Exception:
                logger.warning(
                    "[CKPT] %s: restoring the scheduling policy failed", self.name, exc_info=True
                )

    def _restore_from_checkpoint(self, ckpt: CampaignCheckpoint) -> None:
        """Apply checkpoint state before the first policy cycle.

        Queue items are re-pushed verbatim.
        Active workflows are re-enqueued at HIGH priority (they were running
        when CM died; for block-based tasks the coroutine is gone and must
        restart from scratch).
        Counters and spent are restored so the summary log is accurate.
        """
        # Restore DAG unlock state BEFORE re-pushing queued requests so that
        # enqueue() admits requests for already-satisfied targets immediately.
        self._dep_satisfied.update(ckpt.dep_satisfied)
        self._dep_triggered.update(tuple(k) for k in ckpt.dep_triggered)
        for rec in ckpt.dep_pending:
            self._dep_pending.setdefault(rec.workflow_type, []).append(_request_from_record(rec))

        # Restore counters
        self._instances_run = ckpt.instances_run
        self._completed = ckpt.completed
        self._cancelled = ckpt.cancelled
        self._failed = ckpt.failed
        self._stale_cancels = ckpt.stale_cancels
        self._walltime_cancels = ckpt.walltime_cancels
        self._budget_cancels = ckpt.budget_cancels
        self._resource_cancels = ckpt.resource_cancels
        self._unfit_dropped = ckpt.unfit_dropped
        self._controller_errors = ckpt.controller_errors
        self._policy_cancels = ckpt.policy_cancels
        self._policy_cycles = ckpt.policy_cycles
        self._allocator.restore(self.name, ckpt.spent)
        # What was learned about each workflow type (B3).
        self._type_cost_stats = {k: dict(v) for k, v in ckpt.type_cost_stats.items()}
        self._type_resource_stats = {k: dict(v) for k, v in ckpt.type_resource_stats.items()}
        self._type_totals = {k: dict(v) for k, v in ckpt.type_totals.items()}
        self._allocations = [
            AllocationRecord(**known_fields(AllocationRecord, r, "allocation"))
            for r in ckpt.allocations
        ]
        self._alloc_by_id = {r.workflow_id: r for r in self._allocations}
        self._pending_credit = dict(ckpt.pending_credit)
        raised = ckpt.type_raised or {}
        self._type_raised = {k: dict(v) for k, v in (raised.get("spending") or {}).items()}
        self._type_raised_res = {k: dict(v) for k, v in (raised.get("resources") or {}).items()}
        # Goals as they were (with the controller's changes), and what the
        # scheduling policy and the controller learned (R1).
        if ckpt.goals is not None:
            self._goals = [Goal(**known_fields(Goal, g, "goal")) for g in ckpt.goals]
        # Sticky message values, so workflows launched after the restart get them.
        self._sticky = {t: dict(v) for t, v in (ckpt.sticky_messages or {}).items()}
        self._metric_range = self._restore_ranges(ckpt.metric_range, "metric_range")
        self._metric_range_by_type = {}
        for wf_type, ranges in (ckpt.metric_range_by_type or {}).items():
            if not isinstance(ranges, dict):
                logger.warning(
                    "[CM] %s: checkpoint metric_range_by_type[%r] is not a mapping — dropped",
                    self.name,
                    wf_type,
                )
                continue
            self._metric_range_by_type[str(wf_type)] = self._restore_ranges(
                ranges, f"metric_range_by_type[{wf_type!r}]"
            )
        self._goal_hits = {
            str(k): int(v)
            for k, v in (ckpt.goal_hits or {}).items()
            if isinstance(v, int) and not isinstance(v, bool) and v >= 0
        }
        for what, obj, state in (
            ("scheduling policy", self._policy, ckpt.policy_state),
            ("controller", self.spec.controller, ckpt.controller_state),
        ):
            if state is not None and hasattr(obj, "restore"):
                try:
                    obj.restore(state)
                except Exception:
                    logger.warning(
                        "[CKPT] %s: restoring the %s failed", self.name, what, exc_info=True
                    )

        # Re-push queued requests
        for rec in ckpt.queue:
            self.enqueue(_request_from_record(rec))

        # Re-enqueue workflows that were active — they need to be re-run
        adopted = lost = 0
        for rec in ckpt.active:
            if self._can_adopt(rec):
                self._adopt(rec)
                adopted += 1
                continue
            # It died with AuCaM: charge what it had used, then run it again.
            lost += 1
            if rec.spent_so_far:
                self._allocator.record(self.name, rec.spent_so_far)
            logger.info(
                f"[CKPT] {self.name}: {rec.wf_id} was running — charged "
                f"{rec.spent_so_far or 'nothing'} and queued again"
            )
            orig = _request_from_record(rec.request) if rec.request is not None else None
            req = LaunchRequest(
                workflow_type=rec.workflow_type,
                priority=LaunchPriority.HIGH,  # bump priority for recovery
                enqueued_at=time.time(),
                context={
                    **(orig.context if orig is not None else {}),
                    "recovered_from": rec.wf_id,
                    "original_started_at": rec.started_at,
                },
                requester="cm:recovery",
                spending_limit=orig.spending_limit if orig is not None else None,
                resources=orig.resources if orig is not None else None,
            )
            self.enqueue(req)

        logger.info(
            f"[CKPT] {self.name}: restored "
            f"queued={len(ckpt.queue)} "
            f"held_by_dependencies={len(ckpt.dep_pending)} "
            f"re-enqueued_active={lost} adopted={adopted} "
            f"cycles_before={ckpt.policy_cycles}"
        )

    def _can_adopt(self, rec: ActiveWorkflowRecord) -> bool:
        """Can this workflow, running when AuCaM stopped, still be running now?

        Only a command-line program reporting through a remote DataBackend
        (Redis, Dragon) can outlive AuCaM and be followed without a task handle.
        """
        backend = self.spec.data_backend
        try:
            wfc = self._wf_config(rec.workflow_type)
        except Exception:
            return False
        return (
            wfc.launch_cmd is not None
            and backend is not None
            and backend.endpoint() is not None
            and not hasattr(backend, "sync_get_report")
        )

    def _adopt(self, rec: ActiveWorkflowRecord) -> None:
        """Track a still-running command-line workflow by its reports (R1)."""
        req = (
            _request_from_record(rec.request)
            if rec.request is not None
            else LaunchRequest.make(rec.workflow_type, requester="cm:recovery")
        )
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        inst = _WorkflowInstance(
            wf_id=rec.wf_id,
            workflow_type=rec.workflow_type,
            future=future,
            started_at=rec.started_at,
            request=req,
            spending_limit=rec.spending_limit,
            resources=rec.resources,
        )
        inst.adopted_at = time.time()
        inst.mark_running(rec.started_at, source="the checkpoint")  # it was already running
        self._active[rec.wf_id] = inst
        self._wf_tags[rec.wf_id] = rec.wf_id
        est = self._held_estimate(req, inst.spending_limit)
        self._estimates[rec.wf_id] = est
        self._allocator.set_in_flight(self.name, rec.wf_id, est)
        future.add_done_callback(lambda f, i=inst: self._on_done(f, i))
        logger.info(f"[CKPT] {self.name}: adopted {rec.wf_id}, still running before the restart")

    def _check_adopted(self, live_reports: dict, now: float) -> None:
        """Finish adopted workflows on their "done" report; give up on silent ones."""
        for wf_id, inst in list(self._active.items()):
            if inst.adopted_at is None or inst.future.done():
                continue
            report = live_reports.get(wf_id) or inst.last_report
            if report is not None and getattr(report, "done", False):
                rc = int(report.returncode or 0)
                if rc == 0:
                    inst.future.set_result(None)
                else:
                    self._exit_codes[wf_id] = rc
                    inst.future.set_exception(RuntimeError(f"program exited with {rc}"))
                continue
            wfc = self._wf_config(inst.workflow_type)
            timeout = wfc.stale_timeout_s or max(60.0, 3 * self.spec.policy_interval_s)
            last = report.emitted_at if report is not None else None
            fresh = last is not None and last > inst.adopted_at - timeout
            quiet_since = last if fresh else inst.adopted_at
            if now - quiet_since > timeout:
                # It died with AuCaM after all: charge what it reported, run it again.
                logger.warning(
                    f"[WORKFLOW-{wf_id}] adopted, but no report for {timeout:g}s — "
                    f"treated as lost and queued again"
                )
                self._stale_cancels += 1
                inst.cancel_mode = "forced"
                inst.future.cancel()
                self.enqueue(
                    dataclasses.replace(
                        inst.request,
                        priority=LaunchPriority.HIGH,
                        enqueued_at=time.time(),
                        context={**inst.request.context, "recovered_from": wf_id},
                        requester="cm:recovery",
                    )
                )

    def _restore_ranges(self, ranges: Any, what: str) -> dict[str, list[float]]:
        """`ranges` as [min, max] pairs of numbers, dropping what is not one."""
        restored: dict[str, list[float]] = {}
        for key, rng in (ranges or {}).items():
            pair = [_as_finite_float(v) for v in rng] if isinstance(rng, (list, tuple)) else []
            if len(pair) == 2 and None not in pair:
                restored[str(key)] = [min(pair), max(pair)]
            else:
                logger.warning(
                    "[CM] %s: checkpoint %s[%r] is not a [min, max] pair of numbers — dropped",
                    self.name,
                    what,
                    key,
                )
        return restored
