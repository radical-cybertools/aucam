"""Finishing workflows: results, hooks, allocation history, dependencies.

A mixin of _CampaignInstance (campaign.py), split out of it; its
methods use the instance state that _CampaignInstance.__init__ sets up.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any, NamedTuple

from . import _asyncflow
from ._campaign_support import (
    _fold_report,
    _WorkflowInstance,
    logger,
)
from ._cancelling import _finished_itself
from .checkpoint import SavedRecord
from .reporter import clean_report
from .types import (
    AllocationRecord,
    CampaignDecision,
    LaunchPriority,
    LaunchRequest,
    WorkflowResult,
    WorkflowStatus,
)


class _RelaunchWait(NamedTuple):
    """A failing type's wait before its next launch (times on the monotonic clock)."""

    failures: int  # in a row, a round of runs launched together counting once
    counted_at: float  # when the last of them was counted
    due: float  # no launch before this


def _next_wait(
    before: _RelaunchWait | None, launched: float, now: float, most: float
) -> _RelaunchWait:
    """The wait after one more failure: none at first, then 1, 2, 4 … s up to ``most``.

    It runs from the failed run's launch, so runs that take longer than the wait
    are not held up.  A run launched before the last failure was counted belongs
    to the same round and changes nothing.
    """
    if before is not None and launched < before.counted_at:
        return before
    failures = before.failures + 1 if before is not None else 1
    wait = min(most, 2.0 ** min(failures - 2, 30)) if failures > 1 else 0.0
    return _RelaunchWait(failures, now, launched + wait)


class FinishMixin:
    """Finishing workflows: results, hooks, allocation history, dependencies."""

    def _record_allocation(
        self, inst: _WorkflowInstance, result: WorkflowResult, spent: dict[str, float]
    ) -> None:
        """Add a finished workflow to the allocation history; pass its progress back."""
        try:
            progress = float(
                getattr(self.spec.controller, "progress", lambda r: 0.0)(result) or 0.0
            )
        except Exception:
            logger.warning("[CM] controller.progress() raised", exc_info=True)
            progress = 0.0
        rc = result.returncode
        if rc == 0:
            outcome = "completed"
        elif rc == -1:
            outcome = "cancelled_at_limit" if inst.over_budget else "cancelled"
        else:
            outcome = "failed"
        rec = AllocationRecord(
            workflow_id=inst.wf_id,
            workflow_type=inst.workflow_type,
            outcome=outcome,
            wall_time_s=result.wall_time_s,
            spending_limit=dict(inst.spending_limit),
            resources=dict(inst.resources),
            spent={k: v for k, v in (spent or {}).items() if k != "wall_hours"},
            source=(inst.request.context or {}).get("source"),
            progress=progress,
            finished_at=time.time(),
        )
        self._allocations.append(rec)
        self._alloc_by_id[rec.workflow_id] = rec
        # Credit that arrived before this workflow finished; then pass it, and
        # this workflow's own progress, to the workflows that led to it.
        early = self._pending_credit.pop(rec.workflow_id, 0.0)
        rec.credit += early
        if early + progress > 0:
            self._credit(rec.source, early + progress)

    def _credit(self, wf_id: str | None, amount: float) -> None:
        """Give ``amount`` to ``wf_id`` and every workflow before it in the chain."""
        seen: set[str] = set()
        while wf_id and wf_id not in seen:
            seen.add(wf_id)
            rec = self._alloc_by_id.get(wf_id)
            if rec is None:
                # Not finished yet (e.g. a controller launch it named as source):
                # it gets the credit, and passes it on, when it finishes.
                self._pending_credit[wf_id] = self._pending_credit.get(wf_id, 0.0) + amount
                return
            rec.credit += amount
            wf_id = rec.source

    def _allocation_history(self) -> list[AllocationRecord]:
        """The history, with ``pending`` set for records whose chain is still open."""
        open_ids: set[str] = set()

        def _walk(source: str | None) -> None:
            while source and source not in open_ids:
                open_ids.add(source)
                rec = self._alloc_by_id.get(source)
                source = rec.source if rec is not None else None

        for inst in self._active.values():
            _walk((inst.request.context or {}).get("source"))
        for req in self._queue.candidates():
            _walk((req.context or {}).get("source"))
        for reqs in self._dep_pending.values():
            for req in reqs:
                _walk((req.context or {}).get("source"))
        for rec in self._allocations:
            rec.pending = rec.workflow_id in open_ids and not self._done
        return list(self._allocations)

    def _allocation_rows(self) -> list[SavedRecord]:
        """The history as it is saved and shown, each record converted once."""
        for rec in self._allocations[len(self._alloc_rows) :]:
            self._alloc_rows.append(SavedRecord(rec, changing=("credit", "pending")))
        return self._alloc_rows

    def _on_done(self, fut: asyncio.Future, _inst: _WorkflowInstance) -> None:
        """Account for a finished workflow: status, spending, result, hooks.

        A done-callback: an exception would only be logged by asyncio and skip
        every step after it.  User hooks are guarded one by one in
        _finish_workflow; anything else that raises is caught here and the
        workflow is settled so it never stays active or holds its limit.
        """
        progress: dict[str, Any] = {}
        self._finished_n += 1
        try:
            self._finish_workflow(fut, _inst, progress)
        except Exception:
            self._finish_errors += 1
            logger.exception(
                "[WORKFLOW-%s] error while finishing — settling it (counts may be off)",
                _inst.wf_id,
            )
            self._settle_unfinished(_inst, progress)

    def _call_hook(self, name: str, fn: Callable[..., Any], *args: Any) -> None:
        """Run a user hook; log and count an exception instead of raising."""
        try:
            fn(*args)
        except Exception:
            self._hook_errors[name] = self._hook_errors.get(name, 0) + 1
            logger.error(
                "[CM] %s raised (%d so far) — ignored",
                name,
                self._hook_errors[name],
                exc_info=self._hook_errors[name] <= 3,  # traceback for the first few
            )

    def _settle_unfinished(self, inst: _WorkflowInstance, progress: dict[str, Any]) -> None:
        """Best effort after _finish_workflow raised part-way (see _on_done)."""
        wf_id = inst.wf_id
        steps: list[tuple[str, Callable[[], Any]]] = [
            ("active", lambda: self._active.pop(wf_id, None)),
        ]
        if not progress.get("charged"):
            # Release the run's hold and charge what it was given × run time.
            wall_h = inst.run_seconds() / 3600.0
            charge = {k: rate * wall_h for k, rate in inst.charge_rate.items()}
            for k, amount in inst.reported_spend.items():
                charge.setdefault(k, amount)  # no rate to estimate this one
            steps.append(("in_flight", lambda: self._allocator.clear_in_flight(self.name, wf_id)))
            if charge and wf_id not in self._task_level:
                steps.append(("charge", lambda: self._allocator.record(self.name, charge)))
            steps.append(("estimate", lambda: self._estimates.pop(wf_id, None)))
        result = progress.get("result")
        if result is not None and not progress.get("dag_checked"):
            steps.append(("dependencies", lambda: self._check_dag(result)))
        steps += [
            ("completion_event", self._completion_event.set),
            ("slot_event", self._slot_event.set),
        ]
        for what, step in steps:
            try:
                step()
            except Exception:
                logger.exception("[WORKFLOW-%s] settling %s failed", wf_id, what)

    def _finish_workflow(
        self, fut: asyncio.Future, _inst: _WorkflowInstance, progress: dict[str, Any]
    ) -> None:
        """The body of _on_done; records in ``progress`` how far it got."""
        wfc = self._wf_config(_inst.workflow_type)
        wall = _inst.launch_seconds()
        run_s = _inst.run_seconds()  # charged: time it ran
        if _inst.cancel_handle is not None:
            _inst.cancel_handle.cancel()
        if fut.cancelled() and _inst.cancel_mode is None:
            _inst.cancel_mode = "forced"  # cancelled outside _cancel (e.g. the engine)
            if _asyncflow.is_shut_down(self._flow):
                self._interrupted[_inst.wf_id] = self._active_record(_inst, time.time())
        if _inst.finish:
            # Ended with FINISH: the controller judged it done, so it counts as
            # a completion however it was stopped, and no cancel counter moves.
            rc, status = 0, WorkflowStatus.COMPLETED
            self._completed += 1
            if not fut.cancelled() and fut.exception() is not None:
                logger.warning(
                    "[WORKFLOW-%s] raised while exiting after FINISH: %r",
                    _inst.wf_id,
                    fut.exception(),
                )
        elif fut.cancelled() or _inst.cancel_mode == "graceful":
            # A workflow that exits on its own after CANCEL still counts as
            # cancelled; WorkflowResult.cancel says how it ended.
            rc, status = -1, WorkflowStatus.CANCELLED
            self._cancelled += 1
            # Count the reason here, where the cancellation actually happened:
            # one decided in a policy cycle may never be carried out, because
            # the program finishes first (T2).
            counter = {
                "stale": "_stale_cancels",
                "walltime": "_walltime_cancels",
                "budget": "_budget_cancels",
            }.get(_inst.cancel_counted or "")
            if counter is not None:
                setattr(self, counter, getattr(self, counter) + 1)
            if not fut.cancelled() and fut.exception() is not None:
                logger.warning(
                    "[WORKFLOW-%s] raised while exiting after CANCEL: %r",
                    _inst.wf_id,
                    fut.exception(),
                )
        elif fut.exception() is not None:
            # An exception with a returncode (subprocess.CalledProcessError) or
            # an exit_code (RHAPSODY's TaskExecutionError) says how the
            # workflow's program exited; a signal (negative code)
            # maps to the shell convention 128 + N so that -1 keeps meaning
            # "cancelled".
            code = getattr(fut.exception(), "returncode", None)
            if code is None:
                code = getattr(fut.exception(), "exit_code", None)
            if not isinstance(code, int) or code == 0:
                rc = 1
            else:
                rc = 128 - code if code < 0 else code
            status = WorkflowStatus.FAILED
            self._failed += 1
            exc = fut.exception()
            if exc is not None and _inst.workflow_type not in self._failure_examples:
                # The traceback only reaches the log, which a scheduler job's
                # user may never see (and Dragon can swallow): keep one line
                # for the campaign summary.
                text = f"{type(exc).__name__}: {exc}".strip().splitlines()[0]
                self._failure_examples[_inst.workflow_type] = text[:200]
            logger.error(
                "[WORKFLOW-%s] worker raised",
                _inst.wf_id,
                exc_info=exc,
            )
        else:
            rc, status = 0, WorkflowStatus.COMPLETED
            self._completed += 1

        if rc != -1 and _inst.over_budget:
            # It finished, so it was not cancelled at its limit, and there is
            # no reason to raise the next run's limit: its real cost is a
            # better figure than a guess, and a finished run teaches it.  T2.
            # Reaching this needs the race itself -- a cancellation decided
            # in a policy cycle whose workflow finishes before the decision
            # is applied -- so no test drives it; it is insurance.
            logger.info(f"[WORKFLOW-{_inst.wf_id}] ended before its cancel took effect")
            _inst.over_budget = False

        logger.info(
            f"[WORKFLOW-{_inst.wf_id}] {status.value} wall={wall:.1f}s rc={rc}"
            + (f" cancel={_inst.cancel_mode}" if rc == -1 else "")
            + (" finished" if _inst.finish else "")
            + (f" reason={_inst.reason!r}" if _inst.reason else "")
        )

        _status_to_event = {
            WorkflowStatus.COMPLETED: _asyncflow.TASK_COMPLETED,
            WorkflowStatus.CANCELLED: _asyncflow.TASK_CANCELED,
            WorkflowStatus.FAILED: _asyncflow.TASK_FAILED,
        }
        _tel_kw: dict = {
            "task_id": _inst.wf_id,
            "workflow_id": _inst.wf_id,
            "duration_seconds": wall,
            "attributes": {
                "aucam.campaign": self.name,
                "aucam.wf_type": _inst.workflow_type,
                "aucam.rc": rc,
            },
        }
        if status == WorkflowStatus.FAILED:
            _tel_kw["error_type"] = "unknown"
        _asyncflow.emit(self._flow, self._telemetry, _status_to_event[status], **_tel_kw)

        # Grab the last emitted report synchronously before async delete fires.
        # For in-process (LocalDictBackend) this is always available.
        # For remote backends (Dragon, Redis) use _inst.last_report, which
        # _read_final_report refreshed when the workflow's block ended.
        backend = self.spec.data_backend
        last_report = _inst.last_report
        if hasattr(backend, "sync_get_report"):
            last_report = backend.sync_get_report(_inst.wf_id) or last_report
        if last_report is not None:
            problems: list[str] = []
            last_report = clean_report(last_report, problems)
            problems.extend(getattr(last_report, "cleaned_fields", ()))
            self._note_report_problems(_inst, problems)
        final_metrics: dict = dict(last_report.metrics or {}) if last_report is not None else {}
        final_score = last_report.score if last_report is not None else None
        if last_report is not None:
            _inst.last_report = last_report  # so the final report counts for peak use

        self._completion_event.set()

        self._active.pop(_inst.wf_id, None)
        # Forget this workflow's tasks; end events may never arrive after a cancel.
        for uid in [u for u, (w, _s) in self._task_states.items() if w == _inst.wf_id]:
            del self._task_states[uid]
        self._slot_event.set()

        # Replace the in-flight estimate with the workflow's actual spending.
        # Dimensions a workflow may report besides CPU/GPU hours: its own
        # limit's and the campaign's.
        extra_keys = set(_inst.spending_limit) | set(self._allocator.limits(self.name))
        contribution, resource_profile = self._compute_workflow_spent(
            _inst.wf_id,
            _inst.charge_rate,
            run_s,
            final_metrics,
            extra_keys,
            _inst.reported_spend,
            events_from=_inst.events_from,
        )
        if rc == 0 and _inst.spending_limit:
            # It finished, so it was not cancelled at its limit (T2) -- but a
            # run that went over is worth one line, since no warning was
            # logged for it while it ran.
            over = {
                k: (contribution[k], lim)
                for k, lim in _inst.spending_limit.items()
                if contribution.get(k) is not None and contribution[k] > lim
            }
            if over:
                shown = ", ".join(f"{k}={v:.4g} > {lim:.4g}" for k, (v, lim) in over.items())
                logger.info(
                    f"[WORKFLOW-{_inst.wf_id}] finished over its limit ({shown}); "
                    f"its cost is what the next ones are sized from"
                )
        self._allocator.clear_in_flight(self.name, _inst.wf_id)
        progress["charged"] = True  # from here the hold is released
        # Workflows charged task by task from AsyncFlow events
        # (_on_task_event) are not charged again here for CPU/GPU hours
        # (their events still in flight are recorded when they arrive);
        # their other dimensions (e.g. llm_tokens) come from their reports.
        task_level = _inst.wf_id in self._task_level
        # Any dimension the workflow reported is an exact figure; a report that
        # carries only llm_tokens used to be logged as an estimate.
        hours = ("cpu_hours", "gpu_hours")
        reported = any(final_metrics.get(k) is not None for k in (*contribution, *hours))
        other = {k: v for k, v in contribution.items() if k not in ("cpu_hours", "gpu_hours")}
        if not task_level:
            self._allocator.record(self.name, contribution)
        elif other:
            self._allocator.record(self.name, other)
        self._estimates.pop(_inst.wf_id, None)

        # Sources in order: what the workflow reported, then task telemetry,
        # then resources x run time.  The workflow's own figure comes first
        # because it knows what it spent, and because on most engines it is the
        # only exact source there is: task telemetry needs the engine to emit
        # each task's requested resources, which not every backend does.
        if reported:
            actual_spent = contribution
            spend_method = "exact"
            spend_source = "wf_reported"
            if task_level:
                # Hours it did not report are what its tasks measured, which is
                # what the campaign was charged, not resources x run time.
                said = {
                    k: contribution[k]
                    for k in hours
                    if k in contribution and final_metrics.get(k) is not None
                }
                measured = self._task_usage.get(_inst.wf_id, {})
                actual_spent = {**measured, **other, **said}
                self._compare_spend_sources(_inst, said)
        elif task_level:
            # .get(): a workflow can be marked task-level (TaskCreated) and
            # end before any task was charged (cancelled mid-task, zero
            # duration, or end events still in flight).
            actual_spent = {**dict(self._task_usage.get(_inst.wf_id, {})), **other}
            spend_method = "exact"
            spend_source = "task_telemetry"
        elif contribution:
            actual_spent = contribution
            spend_method = "estimated"
            spend_source = "resources_x_time"
        else:
            actual_spent = contribution
            spend_method = "none"
            spend_source = "not_measured"
        # Update the per-type cost model only from runs that ran to
        # completion on their own: a run that was cancelled, failed, or stopped
        # by FINISH is partial and would bias the mean.  The FINISH case needs
        # excluding explicitly -- the controller stopped it early, but it
        # carries rc == 0 because it counts as a completion, so the returncode
        # alone lets it in.
        if rc == 0 and not _inst.finish and actual_spent:
            self._update_type_cost(_inst.workflow_type, actual_spent)
        self._note_peak_use(_inst)
        if rc == 0 and _inst.peak_use:
            rstats = self._type_resource_stats.setdefault(_inst.workflow_type, {})
            for key, val in _inst.peak_use.items():
                s_ = rstats.setdefault(key, {"n": 0, "mean": 0.0})
                s_["mean"] = (s_["mean"] * s_["n"] + val) / (s_["n"] + 1)
                s_["n"] += 1
        others = "".join(
            f"  {k}={v:.4g}"
            for k, v in sorted(actual_spent.items())
            if k not in ("cpu_hours", "gpu_hours", "wall_hours")
        )
        logger.info(
            "[SPEND] wf_done  wf=%s  method=%s  source=%s  cpu_h=%.4f  gpu_h=%.4f%s  wall_s=%.1f  rc=%s",
            _inst.wf_id,
            spend_method,
            spend_source,
            actual_spent.get("cpu_hours", 0.0),
            actual_spent.get("gpu_hours", 0.0),
            others,
            wall,
            rc,
        )
        result = WorkflowResult(
            workflow_id=_inst.wf_id,
            workflow_type=_inst.workflow_type,
            returncode=rc,
            wall_time_s=wall,
            final_metrics=final_metrics,
            resource_profile=resource_profile,
            final_score=final_score,
            spent=actual_spent,
            spending_limit=dict(_inst.spending_limit),
            over_budget=_inst.over_budget,
            resources=dict(_inst.resources),
            cancel=_inst.cancel_mode if rc == -1 else None,
            finished=_inst.finish,
            reason=_inst.reason,
        )
        progress["result"] = result
        if _inst.reason and (rc == -1 or _inst.finish):
            why = self._stop_reasons.setdefault(_inst.workflow_type, {})
            why[str(_inst.reason)] = why.get(str(_inst.reason), 0) + 1
        if rc == 0:
            if last_report is not None:
                _fold_report(_inst, last_report)
            self._record_metrics(_inst)

        if self.spec.data_backend is not None:
            # One task owns the order.  Two background writes would race, and
            # the clear could land after the CANCEL that _retire_report writes
            # last on purpose -- erasing the only thing that can stop an
            # adopted program.
            #
            # Whether the signal was sent, not how the run ended: a graceful
            # cancel that ran out of grace, or that the shutdown killed, has
            # "forced" written over its mode by then, and its signal would be
            # left behind for a workflow that no longer exists.
            self._write_in_background(
                self._retire_report(
                    _inst,
                    # FINISH stops it too, though it counts as completed.
                    stopped=rc == -1 or _inst.finish,
                    clear_first=_inst.signal_sent or _inst.cancel_mode == "graceful",
                )
            )

        # Update scheduler policy, controller counters, and history.  The policy
        # learns from every workflow, whoever requested it: one launched by a
        # dependency, at the start or after a restart says as much about its
        # type as one the controller asked for.
        self._call_hook("policy.on_outcome", self._policy.on_outcome, _inst.request, result)
        self._call_hook("controller.on_complete", self.spec.controller.on_complete, result)
        self._record_type_totals(result, actual_spent)
        self._raise_after_limit_cancel(_inst)
        self._record_allocation(_inst, result, actual_spent)
        self._history.append(result)
        if len(self._history) > self._history_max:
            self._history.pop(0)

        if wfc.on_completion is not None:
            self._call_hook(f"{wfc.name}.on_completion", wfc.on_completion, result)

        progress["dag_checked"] = True
        self._check_dag(result)
        self._check_quarantine(result, status)
        self._ran_tasks.discard(_inst.wf_id)
        self._check_unchargeable(result, status, spend_source)
        self._note_relaunch_wait(_inst, status)
        self._count_failure(status)

    async def _retire_report(
        self, inst: _WorkflowInstance, stopped: bool, clear_first: bool = False
    ) -> None:
        """Remove a finished workflow's report from the data backend.

        A program followed after a restart has no task to cancel, so CANCEL is
        all that can stop it.  It is sent last, because removing the report
        removes the signal too.  A backend may leave it, so the old one is
        cleared first.  Nor to one that has reported done: it
        would never read it.

        When AuCaM itself is stopping, the next run follows that program again,
        so it gets no CANCEL and its report stays: it may say "done" by now,
        which the last policy cycle did not see and the next run has to.
        """
        backend = self.spec.data_backend
        if inst.adopted_at is not None and inst.wf_id in self._interrupted:
            return
        await backend.delete_report(inst.wf_id)
        if clear_first:
            await backend.clear_signal(inst.wf_id)
        if stopped and inst.adopted_at is not None and not _finished_itself(inst):
            await backend.write_signal(inst.wf_id, CampaignDecision.CANCEL)

    # Structural failure: the workflow failed having produced nothing — a bad
    # backend name, a wrong signature, a missing import.  A run that reported,
    # or whose tasks ran, did real work, and a poor result is the science
    # failing, not the type being broken.
    QUARANTINE_AFTER = 2
    # Spending is no help here: a run with a charge rate is charged that rate
    # times its run time, so even an instant failure costs something, and a run
    # without one is charged nothing however long it ran.
    # Instead, a run that produced nothing has to have failed quickly to count
    # as broken -- generous enough for an engine's launch latency, far below
    # any real workflow.  It only matters for a type that never reports and
    # runs without telemetry: with either, the checks above decide.
    QUARANTINE_MAX_WALL_S = 30.0

    def _is_structural_failure(self, result: WorkflowResult) -> bool:
        produced_nothing = (
            result.final_score is None
            and not result.final_metrics
            and result.workflow_id not in self._ran_tasks
            and result.workflow_id not in self._task_level
        )
        return produced_nothing and result.wall_time_s < self.QUARANTINE_MAX_WALL_S

    def _check_quarantine(self, result: WorkflowResult, status: WorkflowStatus) -> None:
        """Set a workflow type aside once it has failed structurally twice.

        A broken type would otherwise be launched again until the budget ran
        out, or until max_consecutive_failures, which is off by default, ended
        the whole campaign.
        """
        wf_type = result.workflow_type
        if status == WorkflowStatus.COMPLETED:
            self._structural_failures.pop(wf_type, None)
            return
        if status != WorkflowStatus.FAILED or wf_type in self._quarantined:
            return
        if not self._is_structural_failure(result):
            self._structural_failures.pop(wf_type, None)
            return
        n = self._structural_failures.get(wf_type, 0) + 1
        self._structural_failures[wf_type] = n
        if n < self.QUARANTINE_AFTER:
            logger.warning(
                "[CM] %s: %s failed without producing anything (%d of %d before it is set aside)",
                self.name,
                wf_type,
                n,
                self.QUARANTINE_AFTER,
            )
            return
        others = [t for t in self._workflows if t != wf_type and t not in self._quarantined]
        if not others:
            # Setting it aside would leave nothing to run, so there is no
            # campaign to keep going.  max_consecutive_failures is the setting
            # for this case, and it is the user's to make: AuCaM does not end a
            # campaign for failures unless asked to.
            if n == self.QUARANTINE_AFTER:
                logger.error(
                    "[CM] %s: %r keeps failing without producing anything, but it is "
                    "the only workflow type left, so it is not set aside -- there "
                    "would be nothing to run. Set max_consecutive_failures to end a "
                    "campaign whose only type keeps failing.",
                    self.name,
                    wf_type,
                )
            return
        self._quarantine(wf_type, f"{n} runs failed without producing anything")

    def _uncharged(self, result: WorkflowResult, spend_source: str) -> list[str]:
        """The campaign's dimensions AuCaM could not charge this workflow for.

        All of them, if nothing about its spending is known.  Otherwise those its
        own spending limit names -- what it was expected to spend -- that it did
        not report and no charge rate covers.  A type whose limit does not name a
        dimension is not expected to spend it: a simulation in a campaign that
        also limits llm_tokens.
        """
        limits = set(self.spec.budget.spending)
        if spend_source == "not_measured":
            return sorted(limits)
        missing = (limits & set(result.spending_limit)) - set(result.spent)
        if result.workflow_id in self._task_level:
            # Measured task by task: none on record means none used.
            missing -= {"cpu_hours", "gpu_hours"}
        return sorted(missing)

    def _check_unchargeable(
        self, result: WorkflowResult, status: WorkflowStatus, spend_source: str
    ) -> None:
        """Set a type aside when AuCaM has no way to charge what it spends.

        The budget is the one thing a campaign enforces, and it cannot enforce
        it against a type whose spending it never learns: those runs would go on
        against a limit that never moves, and the campaign would finish
        reporting a spend that leaves them out.  So AuCaM says plainly what is
        wrong and stops launching that type, rather than ending a campaign whose
        other types are being charged correctly.

        One completion is proof enough: the run finished on its own and AuCaM
        still had nothing to charge.  A cancelled or failed run proves nothing,
        since it may simply have ended before it could report, so only
        completions count.
        """
        wf_type = result.workflow_type
        if (
            status != WorkflowStatus.COMPLETED
            or result.finished  # cut short by FINISH: it may not have reached its report
            or wf_type in self._quarantined
            or not self.spec.budget.spending
        ):
            return
        missing = self._uncharged(result, spend_source)
        known = self._uncharged_types.setdefault(wf_type, [])
        new = [key for key in missing if key not in known]
        if not new:
            if not known:
                del self._uncharged_types[wf_type]
            return
        known.extend(new)
        if spend_source == "not_measured":
            why = (
                "it completed without reporting its spending, has no task telemetry, and "
                "declares no amount a charge rate comes from, so AuCaM cannot charge it"
            )
        else:
            names = " / ".join(missing)
            reported = ", ".join(sorted(map(str, result.final_metrics))[:8]) or "no metrics"
            why = (
                f"it completed without reporting {names}, which the campaign limits and no "
                f"charge rate covers, so AuCaM cannot charge it (it reported: {reported})"
            )
        others = [t for t in self._workflows if t != wf_type and t not in self._quarantined]
        if not others:
            # Setting it aside would leave nothing to run.  Say so loudly: the
            # campaign carries on with a spend figure that does not include it.
            logger.error(
                "[CM] %s: %r -- %s. It is the only workflow type left, so it is not "
                "set aside -- there would be nothing to run -- and this campaign's "
                "spending will not account for it.",
                self.name,
                wf_type,
                why,
            )
            return
        self._quarantine(wf_type, why)

    def _quarantine(self, wf_type: str, why: str) -> None:
        """Stop launching ``wf_type``; the rest of the campaign carries on."""
        self._quarantined[wf_type] = why
        dropped = self._queue.remove_by_type(wf_type, len(self._queue))
        self._dep_pending.pop(wf_type, None)
        # Its failures are this type's problem, not the campaign's: do not let
        # them end a campaign whose other types are working.
        self._consecutive_failures = 0
        logger.error(
            "[CM] %s: workflow type %r set aside (%s); %d queued request(s) dropped. "
            "The campaign continues without it.",
            self.name,
            wf_type,
            why,
            dropped,
        )
        self._strand_dependents(wf_type)
        self._end_if_goal_type(wf_type)

    def _strand_dependents(self, wf_type: str) -> None:
        """Say which types can now never run: every source of theirs is gone.

        A target is unlocked by a source completing.  With every source of a
        dependency set aside, the target waits for something that will never
        happen, and nothing in the log would say so.

        A stranded type is as gone as a quarantined one, so this runs to a fixed
        point: in a chain A -> B -> D, setting A aside strands B, and B being
        stranded strands D.  ``wf_type`` is the type just set aside; the walk
        starts from everything that is gone, which includes it.
        """
        while True:
            gone = set(self._quarantined) | set(self._stranded)
            newly: dict[str, str] = {}
            for dep in self.spec.dependencies:
                target = dep.target
                if target in self._dep_satisfied or target in gone or target in newly:
                    continue
                sources = {d.source for d in self.spec.dependencies if d.target == target}
                if sources and not sources - gone:
                    newly[target] = f"every source of this type is set aside: {sorted(sources)}"
            if not newly:
                return
            for target, why in newly.items():
                self._stranded[target] = why
                self._dep_pending.pop(target, None)
                logger.error(
                    "[CM] %s: workflow type %r can no longer run: %s",
                    self.name,
                    target,
                    why,
                )

    def _count_goal_met(self) -> bool:
        """The controller's goal_type / goal_n is reached."""
        if vars(self.spec.controller).get("_goal_n") is None:
            return False
        try:
            return not self._count_goal_pending()
        except Exception:  # is_goal_reached() is the controller's own code
            logger.warning("[CM] is_goal_reached() raised", exc_info=True)
            return False

    def _end_if_goal_type(self, wf_type: str) -> None:
        """End the campaign when the goal needs the type that was set aside.

        Nothing else can reach the goal, so the campaign would run to its
        budget achieving nothing.  A goal that is met already does not count: it
        needs the type no more, and others may still be on their way.
        """
        if self._stopping:
            return
        # A stranded type can no more run than a quarantined one: every source
        # that would unlock it is gone, so a goal on it is out of reach too.
        gone = set(self._quarantined) | set(self._stranded)
        needed = vars(self.spec.controller).get("_goal_type")
        blocked = {needed} & gone if needed else set()
        if blocked and self._count_goal_met():
            blocked = set()  # reached already: it needs no more runs
        for goal in self._goals or []:
            wanted = getattr(goal, "workflows", None)
            if wanted and not set(wanted) - gone and not self._goal_state(goal, self._last_obs)[1]:
                blocked |= set(wanted) & gone
        if not blocked:
            return
        self._stopping = True
        logger.error(
            "[CM] %s: the goal needs %s, which can no longer run — ending the campaign",
            self.name,
            ", ".join(repr(t) for t in sorted(blocked)),
        )
        self._start_shutdown("goal_type_quarantined")

    # A reported figure and a measured one that disagree by more than this are
    # worth saying out loud: one of them is wrong, and the campaign is charged
    # the measured one while its outcome shows the reported one.
    SPEND_DISAGREEMENT = 0.2

    def _compare_spend_sources(self, _inst: Any, reported: dict[str, float]) -> None:
        """Say when a workflow's own figure disagrees with what its tasks measured.

        Both exist only on an engine that emits each task's resources.  AuCaM
        charges the campaign from the task events as they arrive, and reports
        the workflow's own figure, so a disagreement shows up as a campaign
        total that does not match the sum of its workflows.  Correcting it would
        mean charging a negative amount and ignoring events still in flight, to
        make a misreported number look right: better to say so and let the
        workflow's author fix it.
        """
        measured = dict(self._task_usage.get(_inst.wf_id, {}))
        for key in reported:
            said, saw = float(reported[key] or 0.0), float(measured.get(key) or 0.0)
            if saw <= 0.0 and said <= 0.0:
                continue
            scale = max(saw, said)
            if abs(said - saw) / scale <= self.SPEND_DISAGREEMENT:
                continue
            logger.warning(
                "[SPEND] %s: reports %s=%.4g but its tasks measured %.4g. The outcome "
                "shows what it reported and the campaign is charged what was measured, "
                "so the two will not add up. Fix what the workflow reports.",
                _inst.wf_id,
                key,
                said,
                saw,
            )

    def _note_relaunch_wait(self, inst: _WorkflowInstance, status: WorkflowStatus) -> None:
        """Space out the launches of a type that keeps failing; a success ends the wait."""
        wf_type = inst.workflow_type
        if status == WorkflowStatus.COMPLETED:
            self._relaunch_waits.pop(wf_type, None)
        elif status == WorkflowStatus.FAILED and self.spec.max_relaunch_wait_s > 0:
            before = self._relaunch_waits.get(wf_type)
            now = time.monotonic()
            wait = _next_wait(before, inst.launched_mono, now, self.spec.max_relaunch_wait_s)
            self._relaunch_waits[wf_type] = wait
            if wait.due > now and wf_type not in self._relaunch_logged:
                self._relaunch_logged.add(wf_type)
                logger.warning(
                    "[CM] %s: %r keeps failing: it waits before it is launched again, %.3g s now "
                    "and longer after every failure, up to %.3g s (max_relaunch_wait_s). "
                    "Other types are not held up.",
                    self.name,
                    wf_type,
                    wait.due - inst.launched_mono,
                    self.spec.max_relaunch_wait_s,
                )

    def _count_failure(self, status: WorkflowStatus) -> None:
        """Count failures in a row; end the campaign at max_consecutive_failures."""
        if status == WorkflowStatus.FAILED:
            self._consecutive_failures += 1
        elif status == WorkflowStatus.COMPLETED:
            self._consecutive_failures = 0
        limit = self.spec.max_consecutive_failures
        if limit is not None and self._consecutive_failures >= limit and not self._stopping:
            self._stopping = True  # no launch before _shutdown() runs
            logger.error(
                "[CM] %s: %d workflows in a row failed (max_consecutive_failures=%d) "
                "— ending the campaign; the first error is logged as 'worker raised'",
                self.name,
                self._consecutive_failures,
                limit,
            )
            self._start_shutdown("consecutive_failures")

    def _check_dag(self, result: WorkflowResult) -> None:
        for dep in self.spec.dependencies:
            if dep.source != result.workflow_type:
                continue
            # Dedup: each source instance triggers each target at most once.
            trigger_key = (result.workflow_id, dep.target)
            if trigger_key in self._dep_triggered:
                continue
            try:
                ok = dep.condition(result)
            except Exception:
                logger.exception(f"[CM] DAG condition for {dep.target} raised")
                ok = False

            if ok:
                self._dep_triggered.add(trigger_key)
                if dep.target in self._quarantined:
                    self._quarantine_dropped += 1  # set aside: never launched again
                    continue
                first_unlock = dep.target not in self._dep_satisfied
                if first_unlock:
                    # Unlock the target type so future enqueue() calls go through.
                    self._dep_satisfied.add(dep.target)
                    held = self._dep_pending.pop(dep.target, [])
                    for req in held:
                        # The completion that released it led to it (credit chain).
                        req.context.setdefault("source", result.workflow_id)
                        self._queue.push(req)
                    if held:
                        # Held requests represent pending work; no extra request.
                        self._slot_event.set()
                        logger.info(
                            f"[CM] DAG {dep.source}→{dep.target} unlocked "
                            f"— released {len(held)} held request(s)"
                        )
                        continue

                # Create one new request for this source completion.
                new_req = LaunchRequest(
                    workflow_type=dep.target,
                    priority=LaunchPriority.NORMAL,
                    enqueued_at=time.time(),
                    context={"reason": "dag", "source": result.workflow_id},
                    requester="dag",
                )
                self._queue.push(new_req)
                self._slot_event.set()
                logger.info(f"[CM] DAG {dep.source}→{dep.target} satisfied — created 1 request(s)")
