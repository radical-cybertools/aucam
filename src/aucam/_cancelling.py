"""Cancelling and pausing workflows, and the automatic cancel rules.

A mixin of _CampaignInstance (campaign.py), split out of it (M1); its
methods use the instance state that _CampaignInstance.__init__ sets up.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress

from ._campaign_support import (
    _WorkflowInstance,
    logger,
)
from .controller import PolicyResult
from .types import (
    CampaignDecision,
)


def _finished_itself(inst: _WorkflowInstance) -> bool:
    """Did the program finish by itself, before AuCaM asked it to stop?

    Its last report is the only evidence available in time: when a report
    puts a workflow over a limit, that report is usually its last and the
    program has already exited, while neither its future nor its exit code
    shows that yet.  A command-line program says so with
    ``aucam-report done --rc N`` (``Reporter().done(rc)`` in Python).

    A report that arrives *after* AuCaM asked is not this case: a workflow
    that stops because it was asked to counts as cancelled (P1).
    """
    report = inst.last_report
    if report is None or not getattr(report, "done", False):
        return False
    asked = inst.cancel_asked_at
    return asked is None or float(getattr(report, "emitted_at", 0.0) or 0.0) <= asked


class CancelMixin:
    """Cancelling and pausing workflows, and the automatic cancel rules."""

    def _grace(self, inst: _WorkflowInstance) -> float:
        """The workflow type's grace period for a graceful cancel (P1)."""
        g = self._wf_config(inst.workflow_type).cancel_grace_s
        return float(self.spec.cancel_grace_s if g is None else g)

    async def _cancel(self, inst: _WorkflowInstance) -> None:
        """Cancel a running workflow (P1).

        With a grace period (WorkflowConfig.cancel_grace_s / CampaignSpec.
        cancel_grace_s) and a DataBackend: send it CANCEL, and cancel the block
        only if it is still running when the grace period ends.  Without one,
        cancel the block at once.  Its in-flight spending stays held against
        the campaign until it ends.
        """
        if inst.future.done() or inst.cancel_mode is not None:
            return
        if _finished_itself(inst):
            # Its last report says the program is done, so there is nothing to
            # cancel -- and cancelling the block now would only abort AuCaM's
            # own read of that last report (T2).
            logger.info(f"[WORKFLOW-{inst.wf_id}] already finished; nothing to cancel")
            return
        inst.cancel_asked_at = time.time()
        grace = self._grace(inst)
        backend = self.spec.data_backend
        if grace > 0 and backend is not None:
            try:
                await backend.write_signal(inst.wf_id, CampaignDecision.CANCEL)
            except Exception:
                logger.warning(
                    "[WORKFLOW-%s] could not send CANCEL; cancelling at once",
                    inst.wf_id,
                    exc_info=True,
                )
                self._force_cancel(inst)
                return
            inst.cancel_mode = "graceful"
            inst.cancel_handle = asyncio.get_running_loop().call_later(
                grace, self._force_cancel, inst, True
            )
            logger.info(f"[WORKFLOW-{inst.wf_id}] CANCEL signal sent; grace {grace:g}s")
        else:
            self._force_cancel(inst)

    def _force_cancel(self, inst: _WorkflowInstance, grace_ended: bool = False) -> None:
        """Cancel the workflow's block now."""
        if inst.future.done():
            return
        if inst.cancel_asked_at is None:
            inst.cancel_asked_at = time.time()
        if grace_ended:
            logger.warning(
                f"[WORKFLOW-{inst.wf_id}] did not exit within its grace period — cancelling"
            )
        inst.cancel_mode = "forced"
        if inst.adopted_at is not None and self.spec.data_backend is not None:
            # No task handle: ask the program to stop; it may keep running.
            logger.warning(
                f"[WORKFLOW-{inst.wf_id}] adopted after a restart — AuCaM cannot stop its "
                f"program; sent CANCEL"
            )
            asyncio.ensure_future(
                self.spec.data_backend.write_signal(inst.wf_id, CampaignDecision.CANCEL)
            )
        inst.future.cancel()

    async def _check_pause_ack(self, inst: _WorkflowInstance, timeout: float) -> None:
        """Cancel a workflow that has not picked up its PAUSE signal in time (P1)."""
        await asyncio.sleep(timeout)
        if self._done or inst.future.done() or inst.cancel_mode is not None:
            return
        backend = self.spec.data_backend
        try:
            pending = await backend.poll_signal(inst.wf_id)
        except Exception:
            logger.debug("[CM] poll_signal(%s) failed", inst.wf_id, exc_info=True)
            return
        if pending == CampaignDecision.PAUSE:
            logger.warning(
                f"[WORKFLOW-{inst.wf_id}] did not acknowledge PAUSE within {timeout:g}s — "
                f"auto-cancel"
            )
            with suppress(Exception):
                await backend.clear_signal(inst.wf_id)
            inst.cancel_counted = inst.cancel_counted or "stale"
            self._stale_cancels += 1
            self._force_cancel(inst)

    def _campaign_limit_hit(self, now: float) -> bool:
        """B6: has actual spending gone past the campaign's limit?

        Actual = charged + what running workflows have used so far (not their
        in-flight estimates).  With CampaignBudget.on_limit == "cancel", the
        caller then ends the campaign, cancelling the running workflows.
        """
        if self.spec.budget.on_limit != "cancel" or not self._active:
            return False
        limits = self._allocator.limits(self.name)
        if not limits:
            return False
        used = dict(self._allocator.spent(self.name))
        for inst in self._active.values():
            for k, v in self._spent_so_far(inst, now, limits).items():
                used[k] = used.get(k, 0.0) + v
        for key, limit in limits.items():
            if used.get(key, 0.0) > limit + 1e-12:
                logger.info(
                    f"[SCHEDULER-{self.name}] campaign spending limit exceeded by actual "
                    f"spending: {key}={used[key]:.4g} > {limit:.4g} — cancelling "
                    f"{len(self._active)} running workflow(s) (on_limit='cancel')"
                )
                return True
        return False

    def _apply_auto_cancels(
        self,
        result: PolicyResult,
        live_reports: dict,
        now: float,
    ) -> None:
        """Inject CANCEL decisions for stale reporters, wall-time overruns, runs
        that spent past their own spending limit, and runs using more resources
        at once than they were given.

        Runs after the controller decides so the controller still sees the
        workflows in the observation.  Auto-cancels never override an existing
        CANCEL decision — they only fill in workflows the controller left as NOOP.
        """
        self._auto_cancelled = set()
        for wf_id, inst in list(self._active.items()):
            if result.decisions.get(wf_id) == CampaignDecision.CANCEL or inst.cancel_mode:
                continue
            if _finished_itself(inst):
                # Its program is done and AuCaM is only waiting to record it:
                # there is nothing left to cancel, and deciding it again every
                # cycle would log a warning and count a cancellation each time.
                # Whatever it went over is said once, at the finish (T2).
                continue
            wfc = self._wf_config(inst.workflow_type)

            # Stale reporter — only fires once the workflow has emitted ≥1 report.
            report = live_reports.get(wf_id)
            if report is not None and wfc.stale_timeout_s is not None:
                gap = now - report.emitted_at
                if gap > wfc.stale_timeout_s:
                    logger.warning(
                        f"[WORKFLOW-{wf_id}] stale reporter "
                        f"gap={gap:.1f}s > {wfc.stale_timeout_s}s — auto-cancel"
                    )
                    result.decisions[wf_id] = CampaignDecision.CANCEL
                    self._auto_cancelled.add(wf_id)
                    inst.cancel_counted = inst.cancel_counted or "stale"
                    self._stale_cancels += 1
                    continue

            # Never started — its task is still waiting in the backend.
            # It is being charged from its launch (B7), so max_wall_time_s
            # and its spending limit would end it eventually; this ends it
            # as soon as the wait itself is too long, and names the reason.
            if wfc.max_start_wait_s is not None and not inst.run_start_known:
                waited = inst.launch_seconds()
                if waited > wfc.max_start_wait_s:
                    logger.warning(
                        f"[WORKFLOW-{wf_id}] never started "
                        f"waited={waited:.1f}s > max_start_wait_s="
                        f"{wfc.max_start_wait_s}s — auto-cancel"
                    )
                    result.decisions[wf_id] = CampaignDecision.CANCEL
                    self._auto_cancelled.add(wf_id)
                    inst.cancel_counted = inst.cancel_counted or "stale"
                    self._stale_cancels += 1
                    continue

            # Wall-time limit — the time it ran, not since it was launched (B7).
            if wfc.max_wall_time_s is not None:
                ran = inst.run_seconds()
                if ran > wfc.max_wall_time_s:
                    logger.warning(
                        f"[WORKFLOW-{wf_id}] max_wall_time_s exceeded "
                        f"ran={ran:.1f}s > {wfc.max_wall_time_s}s — auto-cancel"
                    )
                    result.decisions[wf_id] = CampaignDecision.CANCEL
                    self._auto_cancelled.add(wf_id)
                    inst.cancel_counted = inst.cancel_counted or "walltime"
                    self._walltime_cancels += 1
                    continue

            # Per-run spending limit.
            if inst.spending_limit:
                spent = self._spent_so_far(inst, now)
                over = next(
                    (
                        (k, spent[k], lim)
                        for k, lim in inst.spending_limit.items()
                        if spent.get(k) is not None and spent[k] > lim
                    ),
                    None,
                )
                if over is not None:
                    key, used, lim = over
                    logger.warning(
                        f"[WORKFLOW-{wf_id}] spending limit exceeded "
                        f"{key}={used:.4g} > {lim:.4g} — auto-cancel"
                    )
                    result.decisions[wf_id] = CampaignDecision.CANCEL
                    self._auto_cancelled.add(wf_id)
                    inst.over_budget = True
                    inst.cancel_counted = inst.cancel_counted or "budget"
                    self._budget_cancels += 1
                    continue

            # Resources in use at once.
            if inst.resources:
                used = self._in_use(inst)
                over = next(
                    (
                        (k, used[k], lim)
                        for k, lim in inst.resources.items()
                        if used.get(k) is not None and used[k] > lim + 1e-9
                    ),
                    None,
                )
                if over is not None:
                    key, val, lim = over
                    logger.warning(
                        f"[WORKFLOW-{wf_id}] resources exceeded "
                        f"{key}={val:.4g} > {lim:.4g} — auto-cancel"
                    )
                    result.decisions[wf_id] = CampaignDecision.CANCEL
                    self._auto_cancelled.add(wf_id)
                    inst.over_resources = True
                    inst.cancel_counted = inst.cancel_counted or "resources"
                    self._resource_cancels += 1
