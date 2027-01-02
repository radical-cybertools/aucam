"""Checkpoints, restore, and adopting workflows that outlived a restart.

A mixin of _CampaignInstance (campaign.py), split out of it; its
methods use the instance state that _CampaignInstance.__init__ sets up.
"""

from __future__ import annotations

import asyncio
import dataclasses
import subprocess
import time
from typing import Any

from ._campaign_support import (
    _as_finite_float,
    _request_from_record,
    _request_record,
    _saved_state,
    _WorkflowInstance,
    logger,
)
from .checkpoint import (
    ActiveWorkflowRecord,
    CampaignCheckpoint,
    SavedRecords,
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
        # With the priority each was made with; its waiting time is kept too, so
        # a request that has aged in the queue ages again after a restart.
        queue_records = [_request_record(req) for req in self._queue.candidates()]
        queue_records += [
            _request_record(r) for reqs in self._awaiting_config.values() for r in reqs
        ]
        active_records = [
            self._active_record(inst, now) for inst in self._active.values()
        ] + self._awaiting_resume
        paused = [rec.wf_id for rec in active_records if rec.wf_id in self._paused_ids]
        # A restart charges an active workflow's spent_so_far, so what its
        # finished tasks were charged moves out of ``spent``: it counts once.
        spent = self._allocator.spent(self.name)
        for wf_id in self._active:
            for key, amount in self._task_usage.get(wf_id, {}).items():
                spent[key] = max(0.0, spent.get(key, 0.0) - amount)
        return CampaignCheckpoint(
            campaign_name=self.name,
            queue=queue_records,
            added_workflows=sorted(self._added_types | self._types_to_add_again),
            active=active_records,
            paused_wf_ids=paused,
            dep_satisfied=list(self._dep_satisfied),
            dep_triggered=[list(k) for k in self._dep_triggered],
            dep_pending=[_request_record(r) for reqs in self._dep_pending.values() for r in reqs],
            spent=spent,
            instances_run=self._instances_run,
            completed=self._completed,
            cancelled=self._cancelled,
            failed=self._failed,
            stale_cancels=self._stale_cancels,
            walltime_cancels=self._walltime_cancels,
            budget_cancels=self._budget_cancels,
            unfit_dropped=self._unfit_dropped,
            controller_errors=self._controller_errors,
            policy_cancels=self._policy_cancels,
            policy_cycles=self._policy_cycles,
            type_cost_stats=self._type_cost_stats,
            type_resource_stats=self._type_resource_stats,
            type_totals=self._type_totals,
            type_raised={"spending": self._type_raised},
            allocations=SavedRecords.of(self._allocation_rows()),
            pending_credit=dict(self._pending_credit),
            goals=[dataclasses.asdict(g) for g in self._goals],
            metric_range={k: list(v) for k, v in self._metric_range.items()},
            metric_range_by_type={
                t: {k: list(v) for k, v in ranges.items()}
                for t, ranges in self._metric_range_by_type.items()
            },
            goal_hits=dict(self._goal_hits),
            policy_state=_saved_state(self._policy, "scheduling policy"),
            controller_state=_saved_state(self.spec.controller, "controller"),
            model_usage=dict(self._model_usage),
        )

    def _active_record(self, inst: _WorkflowInstance, now: float) -> ActiveWorkflowRecord:
        """A running workflow as a checkpoint record."""
        so_far = self._spent_so_far(inst, now, self._spend_keys(inst))
        # No less than its tasks were charged, if it reports less than that.
        for key, amount in self._task_usage.get(inst.wf_id, {}).items():
            so_far[key] = max(so_far.get(key, 0.0), amount)
        return ActiveWorkflowRecord(
            wf_id=inst.wf_id,
            workflow_type=inst.workflow_type,
            started_at=inst.started_at,
            request=_request_record(inst.request),
            spending_limit=dict(inst.spending_limit),
            resources=dict(inst.resources),
            spent_so_far=so_far,
        )

    def _keep_interrupted(self, ckpt: CampaignCheckpoint) -> None:
        """Put the workflows that stopping the campaign cancelled back in ``active``.

        They were cancelled because AuCaM stopped, not because anyone decided
        against them, so the next run takes them up as it does after a crash.
        They are charged already, and a restart charges an active workflow's
        ``spent_so_far``: that amount moves out of ``spent`` so it counts once.
        One that completed, failed or went over its limit meanwhile is over.
        """
        for wf_id, rec in self._interrupted.items():
            ended = self._alloc_by_id.get(wf_id)
            if wf_id in self._active or ended is None or ended.outcome != "cancelled":
                continue
            rec.spent_so_far = dict(ended.spent)
            for key, amount in ended.spent.items():
                ckpt.spent[key] = max(0.0, ckpt.spent.get(key, 0.0) - amount)
            ckpt.active.append(rec)
            if wf_id in self._paused_ids:
                ckpt.paused_wf_ids.append(wf_id)

    def _checkpoint_path(self):
        if self.spec.checkpoint_dir is None:
            return None
        return checkpoint_path(self.spec.checkpoint_dir, self.name)

    def _save_checkpoint(self, finished: bool = False) -> None:
        path = self._checkpoint_path()
        if path is None:
            return
        self._ckpt_seq += 1
        try:
            ckpt = self._build_checkpoint()
        except Exception:
            # At the very end of a campaign: its outcome matters more.
            logger.warning("[CKPT] %s: no final checkpoint", self.name, exc_info=True)
            return
        if finished:
            ckpt.finished = True
            ckpt.exit_reason = self._exit_reason
        else:
            self._keep_interrupted(ckpt)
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
        """Only what was learned: per-type costs and resource use, and the
        scheduling policy's state — for a new run after a finished one."""
        self._type_cost_stats = {k: dict(v) for k, v in ckpt.type_cost_stats.items()}
        self._type_resource_stats = {k: dict(v) for k, v in ckpt.type_resource_stats.items()}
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
        Active workflows are re-enqueued with the priority they had (they were
        running when CM died; for block-based tasks the coroutine is gone and
        must restart from scratch).
        Counters and spent are restored so the summary log is accurate.
        Requests for a type the controller had added wait until it adds that
        type again: a checkpoint cannot hold the workflow's code.
        """
        self._types_to_add_again = set(ckpt.added_workflows) - set(self._workflows)
        if self._types_to_add_again:
            logger.info(
                "[CKPT] %s: requests for %s wait until the controller adds these types again",
                self.name,
                sorted(self._types_to_add_again),
            )
        # Restore DAG unlock state BEFORE re-pushing queued requests so that
        # enqueue() admits requests for already-satisfied targets immediately.
        self._dep_satisfied.update(ckpt.dep_satisfied)
        self._dep_triggered.update(tuple(k) for k in ckpt.dep_triggered)

        # Restore counters
        self._instances_run = ckpt.instances_run
        self._completed = ckpt.completed
        self._cancelled = ckpt.cancelled
        self._failed = ckpt.failed
        self._stale_cancels = ckpt.stale_cancels
        self._walltime_cancels = ckpt.walltime_cancels
        self._budget_cancels = ckpt.budget_cancels
        self._unfit_dropped = ckpt.unfit_dropped
        self._controller_errors = ckpt.controller_errors
        self._policy_cancels = ckpt.policy_cancels
        self._policy_cycles = ckpt.policy_cycles
        self._model_usage = {k: float(v) for k, v in (ckpt.model_usage or {}).items()}
        self._allocator.restore(self.name, ckpt.spent)
        # What was learned about each workflow type.
        self._type_cost_stats = {k: dict(v) for k, v in ckpt.type_cost_stats.items()}
        self._type_resource_stats = {k: dict(v) for k, v in ckpt.type_resource_stats.items()}
        self._type_totals = {k: dict(v) for k, v in ckpt.type_totals.items()}
        self._allocations = [
            AllocationRecord(**known_fields(AllocationRecord, r, "allocation"))
            for r in ckpt.allocations
        ]
        self._alloc_by_id = {r.workflow_id: r for r in self._allocations}
        self._alloc_rows = []
        self._pending_credit = dict(ckpt.pending_credit)
        raised = ckpt.type_raised or {}
        self._type_raised = {k: dict(v) for k, v in (raised.get("spending") or {}).items()}
        # Goals as they were (with the controller's changes), and what the
        # scheduling policy and the controller learned.
        if ckpt.goals is not None:
            self._goals = [Goal(**known_fields(Goal, g, "goal")) for g in ckpt.goals]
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

        # Re-push queued requests, and those held by a dependency: held again, or
        # queued if the spec no longer has that dependency.
        for rec in [*ckpt.queue, *ckpt.dep_pending]:
            self.enqueue(_request_from_record(rec))

        # Workflows that were active: follow those that still run, run the rest again
        self._paused_ids = set(ckpt.paused_wf_ids or [])
        adopted = lost = 0
        for rec in ckpt.active:
            if rec.workflow_type in self._types_to_add_again and self._programs_may_outlive_us():
                # Only its type says whether it still runs: wait for the
                # controller to add it (_add_workflow resumes it then).
                self._awaiting_resume.append(rec)
            elif self._resume(rec):
                adopted += 1
            else:
                lost += 1

        logger.info(
            f"[CKPT] {self.name}: restored "
            f"queued={len(ckpt.queue)} "
            f"held_by_dependencies={len(ckpt.dep_pending)} "
            f"re-enqueued_active={lost} adopted={adopted} "
            f"waiting_for_their_type={len(self._awaiting_resume)} "
            f"cycles_before={ckpt.policy_cycles}"
        )

    def _resume(self, rec: ActiveWorkflowRecord) -> bool:
        """Follow a workflow that was running when AuCaM stopped, or run it again.

        True if it is still running and is followed.
        """
        if self._can_adopt(rec):
            self._adopt(rec)
            return True
        # It died with AuCaM: charge what it had used, then run it again.
        if rec.spent_so_far:
            self._allocator.record(self.name, rec.spent_so_far)
        logger.info(
            f"[CKPT] {self.name}: {rec.wf_id} was running — charged "
            f"{rec.spent_so_far or 'nothing'} and queued again"
        )
        orig = _request_from_record(rec.request) if rec.request is not None else None
        self.enqueue(
            LaunchRequest(
                workflow_type=rec.workflow_type,
                # As the controller asked, and as old as it was, so that it goes
                # before newer requests of its priority and type.
                priority=orig.priority if orig is not None else LaunchPriority.NORMAL,
                enqueued_at=orig.enqueued_at if orig is not None else rec.started_at,
                context={
                    **(orig.context if orig is not None else {}),
                    "recovered_from": rec.wf_id,
                    "original_started_at": rec.started_at,
                },
                requester="cm:recovery",
                spending_limit=orig.spending_limit if orig is not None else None,
                resources=orig.resources if orig is not None else None,
                exact=orig.exact if orig is not None else False,
            )
        )
        return False

    def _programs_may_outlive_us(self) -> bool:
        """Does the data backend let a program report without AuCaM running?"""
        backend = self.spec.data_backend
        return (
            backend is not None
            and backend.endpoint() is not None
            and not hasattr(backend, "sync_get_report")
        )

    def _can_adopt(self, rec: ActiveWorkflowRecord) -> bool:
        """Can this workflow, running when AuCaM stopped, still be running now?

        Only a program reporting through a remote DataBackend (Redis, Dragon)
        can outlive AuCaM and be followed without a task handle, and only its
        type can say that it does (WorkflowConfig.survives_restart).
        """
        try:
            wfc = self._wf_config(rec.workflow_type)
        except Exception:
            return False
        return wfc.survives_restart and self._programs_may_outlive_us()

    def _adopt(self, rec: ActiveWorkflowRecord) -> None:
        """Track a workflow whose program is still running by its reports."""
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
            # A declaration from the spec, not run state, so it is read from the
            # spec rather than carried in the checkpoint.
            cost_rate=getattr(self._workflows.get(rec.workflow_type), "cost_rate", None),
            resources=rec.resources,
        )
        inst.adopted_at = time.time()
        # Still waiting for its RESUME: its silence does not mean that it is lost.
        inst.paused = rec.wf_id in self._paused_ids
        inst.mark_running(rec.started_at, source="the checkpoint")  # it was already running
        self._active[rec.wf_id] = inst
        self._wf_tags[rec.wf_id] = rec.wf_id
        est = self._held_estimate(req, inst.spending_limit)
        self._estimates[rec.wf_id] = est
        self._allocator.set_in_flight(self.name, rec.wf_id, est)
        future.add_done_callback(lambda f, i=inst: self._on_done(f, i))
        logger.info(f"[CKPT] {self.name}: adopted {rec.wf_id}, still running before the restart")

    # A paused program that is all there is left is given up after this many times
    # the silence that counts as lost (10 min by default).
    PAUSED_PATIENCE = 10

    def _note_only_paused(self, now: float) -> None:
        """Keep the time since when nothing runs but paused, followed programs."""
        if self._active and all(
            i.paused and i.adopted_at is not None and not i.future.done()
            for i in self._active.values()
        ):
            if self._only_paused_since is None:
                self._only_paused_since = now
        else:
            self._only_paused_since = None
            self._only_paused_logged = False

    def _check_adopted(self, live_reports: dict, now: float) -> None:
        """Finish adopted workflows on their "done" report; give up on silent ones.

        A paused one is silent because AuCaM asked it to be, so only its RESUME
        starts its clock.  But it may have died, and nothing would show that:
        where no other workflow runs, the campaign would wait for good if the
        controller never sends one.  So that wait has a limit.
        """
        self._note_only_paused(now)
        for wf_id, inst in list(self._active.items()):
            if inst.adopted_at is None or inst.future.done():
                continue
            report = live_reports.get(wf_id) or inst.last_report
            if report is not None and getattr(report, "done", False):
                rc = int(report.returncode or 0)
                if rc == 0:
                    inst.future.set_result(None)
                else:
                    inst.future.set_exception(subprocess.CalledProcessError(rc, inst.workflow_type))
                continue
            wfc = self._wf_config(inst.workflow_type)
            timeout = wfc.stale_timeout_s or max(60.0, 3 * self.spec.policy_interval_s)
            if inst.paused:
                since = self._only_paused_since
                if since is None or now - since <= timeout:
                    continue
                limit = self.PAUSED_PATIENCE * timeout
                if now - since <= limit:
                    if not self._only_paused_logged:
                        self._only_paused_logged = True
                        logger.warning(
                            "[CM] %s: only programs paused before the restart are left (%s). "
                            "They wait for the controller's RESUME (obs['paused'] names them); "
                            "without one within %g s they are run again",
                            self.name,
                            ", ".join(self._active),
                            limit,
                        )
                    continue
                self._give_up(
                    inst, f"paused, and no RESUME for {limit:g}s with nothing else running"
                )
                continue
            last = report.emitted_at if report is not None else None
            fresh = last is not None and last > inst.adopted_at - timeout
            quiet_since = inst.quiet_since(last if fresh else inst.adopted_at)
            if now - quiet_since > timeout and inst.cancel_mode is not None:
                # It was asked to stop and went silent: it has stopped.
                logger.info(f"[WORKFLOW-{wf_id}] adopted, silent since its CANCEL — ended")
                inst.future.cancel()
            elif now - quiet_since > timeout:
                self._give_up(inst, f"no report for {timeout:g}s")

    def _give_up(self, inst: _WorkflowInstance, why: str) -> None:
        """An adopted workflow died with AuCaM after all: charge what it reported,
        run it again.  If it does live, it is sent CANCEL (_retire_report)."""
        logger.warning(
            f"[WORKFLOW-{inst.wf_id}] adopted, but {why} — treated as lost and queued again"
        )
        self._stale_cancels += 1
        inst.cancel_mode = "forced"
        inst.future.cancel()
        self.enqueue(
            dataclasses.replace(
                inst.request,
                context={**inst.request.context, "recovered_from": inst.wf_id},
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
