"""Spending and resource accounting: costs, telemetry, task events.

A mixin of _CampaignInstance (campaign.py), split out of it; its
methods use the instance state that _CampaignInstance.__init__ sets up.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from . import _asyncflow
from ._campaign_support import (
    _as_finite_float,
    _correlate_events,
    _reported_amount,
    _WorkflowInstance,
    logger,
)
from .reporter import _warn_once
from .types import (
    RESOURCE_KEYS,
    WorkflowResult,
)


class AccountingMixin:
    """Spending and resource accounting: costs, telemetry, task events."""

    def _update_type_cost(self, wf_type: str, contribution: dict[str, float]) -> None:
        """Update per-type cost statistics with the actual spending of a completed workflow."""
        stats = self._type_cost_stats.setdefault(wf_type, {})
        for key, val in contribution.items():
            s = stats.setdefault(key, {"n": 0, "mean": 0.0})
            n = s["n"]
            s["mean"] = (s["mean"] * n + val) / (n + 1)
            s["n"] = n + 1
            if s["n"] == self.spec.min_cost_samples:
                # The learned cost takes over from what was raised without it.
                self._type_raised.get(wf_type, {}).pop(key, None)

    def _learned_cost(self, wf_type: str, min_samples: int | None = None) -> dict[str, float]:
        """The mean actual cost of a type's successful workflows, once ``min_samples``
        have finished (per dimension; empty before)."""
        if min_samples is None:
            min_samples = self.spec.min_cost_samples
        stats = self._type_cost_stats.get(wf_type, {})
        result: dict[str, float] = {}
        for key, s in stats.items():
            if s["n"] >= min_samples:
                result[key] = s["mean"]
        return result

    def _compute_workflow_spent(
        self,
        wf_id: str,
        charge_rate: dict[str, float],
        wall_s: float,
        final_metrics: dict,
        extra_keys: Iterable[str] = (),
        reported_spend: dict[str, float] | None = None,
        events_from: int = 0,
    ) -> tuple[dict[str, float], dict]:
        """Compute actual spending and observability profile for one completed workflow.

        Returns (spending_contribution, resource_profile).

        In order of priority, per dimension:
          1. Reported: values the workflow emitted via reporter.emit().
          2. Resources × run time: the CPUs / GPUs it was given × its run time
             (``charge_rate`` per hour), for cpu_hours and gpu_hours.
          3. The last amount it reported (``reported_spend``), for a dimension
             with no charge rate — otherwise a broken value in its final
             report would charge nothing for that dimension at all.
          4. Otherwise not charged.  Node telemetry is not a source: it goes
             into the profile only.
        """
        spending: dict[str, float] = {}

        # 1. Reported values take top priority.
        # Always check cpu_hours/gpu_hours; also any other dimension of the
        # workflow's limit or the campaign's (e.g. llm_tokens).
        reported_keys = ({"cpu_hours", "gpu_hours"} | set(extra_keys)) - {"wall_hours"}
        for key in reported_keys:
            val = _reported_amount(final_metrics.get(key))
            if val is not None:
                spending[key] = val

        # 2. The resources it was given × its run time.
        wall_h = wall_s / 3600.0
        for key, rate in charge_rate.items():
            if key not in spending:
                spending[key] = rate * wall_h

        # 3. A dimension with no charge rate (llm_tokens and other
        # reported-only ones) cannot be estimated, so a broken value in the
        # final report would charge nothing at all for it.  Charge what the
        # workflow last reported instead.
        for key, amount in (reported_spend or {}).items():
            spending.setdefault(key, amount)

        # Observability profile: actual utilisation data for WorkflowResult.resource_profile.
        # Priority: asyncflow JSONL telemetry (CM-side) → workflow-reported resource_usage.
        prof: dict = {}
        telemetry = self._telemetry
        node_id = final_metrics.get("node_id") or final_metrics.get("node") or None
        if telemetry is not None:
            try:
                prof = self._correlate_from_jsonl(
                    wf_id, wall_s, telemetry, node_id=node_id, events_from=events_from
                )
            except Exception:
                logger.debug("[CM] JSONL correlation failed for %s", wf_id, exc_info=True)
        if not prof:
            rp = final_metrics.get("resource_usage")
            if isinstance(rp, dict):
                prof = rp

        return spending, prof

    def _correlate_from_jsonl(
        self,
        wf_id: str,
        wall_s: float,
        telemetry: Any,
        node_id: str | None = None,
        events_from: int = 0,
    ) -> dict:
        """Find the block's time window and average its ResourceUpdate samples.

        Returns the resource profile, or {} when no events for wf_id or no
        ResourceUpdate samples are in range.

        Live path: reads from the in-memory _event_log so the result is available
        immediately in _on_done, before the background JSONL writer has flushed.
        Post-hoc path (when event_log is absent):
        reads from the settled JSONL file on disk.

        ``events_from`` is how long the log was when the workflow was launched:
        nothing before that is about it.
        """
        # ── Live path: in-memory event log (always current, no flush race) ──────
        event_log = _asyncflow.event_log(telemetry)
        if event_log:

            def _iter_log():
                for ev in event_log[events_from:]:
                    yield {
                        "event_type": getattr(ev, "event_type", None),
                        "event_time": getattr(ev, "event_time", None),
                        "task_id": getattr(ev, "task_id", None),
                        "cpu_percent": getattr(ev, "cpu_percent", None),
                        "memory_percent": getattr(ev, "memory_percent", None),
                        "node_id": getattr(ev, "node_id", None),
                    }

            return _correlate_events(wf_id, wall_s, _iter_log(), node_id=node_id)

        # ── Post-hoc path: read from the settled JSONL file ──────────────────────
        ckpt_path = self._telemetry_dir
        session_id = _asyncflow.session_id(telemetry)
        if not ckpt_path or not session_id:
            return {}

        matches = _asyncflow.telemetry_files(ckpt_path, session_id)
        if not matches:
            return {}

        # An engine reused for several campaigns has one file per run.
        jsonl_path = max(matches, key=lambda p: p.stat().st_mtime)
        try:

            def _iter_jsonl():
                with open(jsonl_path) as fh:
                    for raw in fh:
                        raw = raw.strip()
                        if not raw:
                            continue
                        try:
                            yield json.loads(raw)
                        except json.JSONDecodeError:
                            continue

            return _correlate_events(wf_id, wall_s, _iter_jsonl(), node_id=node_id)
        except OSError:
            return {}

    def _track_task_state(self, etype: str, tag: Any, task_uid: Any) -> None:
        """Record a task's state for task_counts(); blocks are not tasks."""
        if not task_uid or not tag or _asyncflow.is_unit(task_uid):
            return
        if etype in _asyncflow.TASK_END_EVENTS:
            self._task_states.pop(task_uid, None)
            return
        state = _asyncflow.TASK_STATE_OF.get(etype)
        if state is None:
            return
        wf_id = self._wf_tags.get(tag)
        if wf_id is None:
            return
        prev = self._task_states.get(task_uid)
        order = self._TASK_STATES
        if prev is None or order.index(state) > order.index(prev[1]):
            self._task_states[task_uid] = (wf_id, state)

    def task_counts(self) -> dict[str, int]:
        """Number of this campaign's AsyncFlow tasks in each state."""
        counts = dict.fromkeys(self._TASK_STATES, 0)
        for _wf_id, state in self._task_states.values():
            counts[state] += 1
        return counts

    def _note_no_task_resources(self) -> None:
        """Say once that task telemetry cannot measure spending on this engine.

        Charging a workflow from its tasks needs each task event to carry the
        resources it asked for.  An engine that tags its events but omits those
        leaves AuCaM with nothing to multiply by a duration, so spending falls
        back to what workflows report, else resources x run time.  Silently,
        until now: an operator who turned telemetry on to get measured figures
        had no way to learn they were not getting them.
        """
        if self._warned_no_task_resources:
            return
        self._warned_no_task_resources = True
        logger.warning(
            "[SPEND] %s: this engine's task events carry no resources, so spending "
            "cannot be measured from them. It comes from what each workflow reports "
            "(cpu_hours / gpu_hours), else from resources x run time. Have workflows "
            "report their spending for exact figures.",
            self.name,
        )

    def _task_observation(self) -> dict | None:
        """obs["tasks"]: this campaign's AsyncFlow task counts per state.

        None when AsyncFlow telemetry is off (no task events to count).
        """
        if not self._tracking_tasks:
            return None
        return self.task_counts()

    def _on_task_event(self, event: Any) -> None:
        """Charge a workflow from AsyncFlow task events (telemetry subscriber).

        Uses the task's requested resources (``attributes["resources"]``,
        emitted by radical.asyncflow) × ``duration_seconds``.  A workflow switches
        to task-level accounting on the first ``TaskCreated`` event tagged with
        it; its completion-time estimate is then not charged.  While it runs,
        its in-flight estimate is reduced by what has already been charged.
        """
        etype = getattr(event, "event_type", "")
        attrs = getattr(event, "attributes", None) or {}
        res = attrs.get("resources")
        tag = _asyncflow.event_tag(event)
        task_uid = getattr(event, "task_id", None)
        self._track_task_state(etype, tag, task_uid)
        if tag and not res and etype in (_asyncflow.TASK_STARTED, *_asyncflow.TASK_END_EVENTS):
            self._note_no_task_resources()

        # Inner-block registration: asyncflow emits TaskCreated (no resources)
        # for every block, tagged with its parent block/workflow.  If the parent
        # is already mapped, propagate the mapping to the child so tasks inside
        # nested blocks are charged to the same wf_id.
        if not res and etype == _asyncflow.TASK_CREATED and tag and task_uid:
            if _asyncflow.is_unit(task_uid):
                parent_wf_id = self._wf_tags.get(tag)
                if parent_wf_id is not None and task_uid not in self._wf_tags:
                    self._wf_tags[task_uid] = parent_wf_id
                    logger.debug(
                        "[BLOCK-TAG] inner block wf=%s parent=%s child=%s",
                        parent_wf_id,
                        tag,
                        task_uid,
                    )
            return

        if not tag:
            return
        wf_id = self._wf_tags.get(tag)
        if wf_id is None:
            return

        # One of its tasks runs, so it does.  Not a block starting, nor AuCaM's
        # own event for the launch (task_id == wf_id): both come before the work.
        if (
            etype == _asyncflow.TASK_STARTED
            and task_uid != wf_id
            and not _asyncflow.is_unit(task_uid)
        ):
            self._ran_tasks.add(wf_id)
            started = self._active.get(wf_id)
            if started is not None:
                started.mark_running(getattr(event, "event_time", None), source="a task event")
        if not res:
            return

        if etype == _asyncflow.TASK_CREATED:
            self._task_level.add(wf_id)
            return

        if etype == _asyncflow.TASK_STARTED:
            self._task_level.add(wf_id)
            if task_uid:
                self._active_tasks[task_uid] = {
                    "wf_id": wf_id,
                    "resources": res,
                    "start_time": getattr(event, "event_time", None),
                }
            logger.info(
                "[SPEND] task_started  wf=%s  task=%s  cpus=%.0f  gpus=%.0f",
                wf_id,
                task_uid,
                float(res.get("cpus", 0)),
                float(res.get("gpus", 0)),
            )
            return

        if etype not in _asyncflow.TASK_END_EVENTS:
            return

        # Remove from active-tasks window before computing burn rate.
        if task_uid:
            self._active_tasks.pop(task_uid, None)

        self._task_level.add(wf_id)
        hours = float(getattr(event, "duration_seconds", 0.0) or 0.0) / 3600.0
        usage = {
            "cpu_hours": float(res.get("cpus", 0.0)) * hours,
            "gpu_hours": float(res.get("gpus", 0.0)) * hours,
        }
        usage = {k: v for k, v in usage.items() if v > 0.0}
        if not usage:
            return
        self._allocator.record(self.name, usage)
        charged = self._task_usage.setdefault(wf_id, {})
        for k, v in usage.items():
            charged[k] = charged.get(k, 0.0) + v
        inst = self._active.get(wf_id)
        if inst is not None:
            # Charges are already in `spent`; in-flight is what is still expected.
            est = self._estimates.get(wf_id, {})
            remaining = {
                k: max(0.0, v - charged.get(k, 0.0)) for k, v in est.items() if k != "wall_hours"
            }
            self._allocator.set_in_flight(self.name, wf_id, remaining)
        frac = self._allocator.spending_fraction(self.name)
        logger.info(
            "[SPEND] task_charged  wf=%s  task=%s  cpu_h=%.4f  gpu_h=%.4f"
            "  wf_cpu_h=%.4f  wf_gpu_h=%.4f  budget_used=%.1f%%",
            wf_id,
            task_uid,
            usage.get("cpu_hours", 0.0),
            usage.get("gpu_hours", 0.0),
            charged.get("cpu_hours", 0.0),
            charged.get("gpu_hours", 0.0),
            frac * 100,
        )

    def _raise_after_limit_cancel(self, inst: _WorkflowInstance) -> None:
        """A workflow cancelled at its own limit: give the next of its type more.

        The limit it passed × (1 + size_margin), and no less than the type's
        starting value.  Otherwise a limit that is too low, declared or learned
        from a few cheap workflows, gets every later one cancelled, and nothing
        is learned from a cancelled workflow.
        """
        margin = 1.0 + float(getattr(self._policy, "size_margin", 0.25))
        if inst.over_budget:
            raised = self._type_raised.setdefault(inst.workflow_type, {})
            start = self._wf_config(inst.workflow_type).spending_limit
            for k, v in inst.spending_limit.items():
                if inst.over_key in (None, k):
                    raised[k] = max(raised.get(k, 0.0), v * margin, start.get(k) or 0.0)
            logger.info(
                f"[SCHEDULER-{self.name}] {inst.workflow_type}: cancelled at its limit — "
                f"next ones get {raised}"
            )

    def _record_type_totals(self, result: WorkflowResult, spent: dict[str, float]) -> None:
        """Add one finished workflow to its type's totals (``budget["by_type"]``)."""
        t = self._type_totals.setdefault(
            result.workflow_type,
            {
                "completed": 0,
                "finished": 0,  # of the completions, those ended with FINISH
                "cancelled": 0,
                "failed": 0,
                "spent": {},
                "score_sum": 0.0,
                "score_n": 0,
            },
        )
        rc = result.returncode
        t["completed" if rc == 0 else "cancelled" if rc == -1 else "failed"] += 1
        # Absent in a restored checkpoint written before FINISH existed.
        t["finished"] = t.get("finished", 0) + int(getattr(result, "finished", False))
        for k, v in (spent or {}).items():
            if k != "wall_hours":
                t["spent"][k] = t["spent"].get(k, 0.0) + float(v)
        # One NaN in the sum would make the type's mean score NaN for good.
        score = _as_finite_float(result.final_score)
        if rc == 0 and score is not None:
            t["score_sum"] += score
            t["score_n"] += 1

    def _spend_keys(self, inst: _WorkflowInstance) -> set[str]:
        """Dimensions to measure for a workflow: CPU/GPU hours and the limits'."""
        keys = {"cpu_hours", "gpu_hours", *self._allocator.limits(self.name)}
        keys |= set(inst.spending_limit)
        keys.discard("wall_hours")
        return keys

    def _spent_so_far(
        self, inst: _WorkflowInstance, now: float, keys: Iterable[str] | None = None
    ) -> dict[str, float]:
        """A running workflow's spending so far, per dimension of its limit (or ``keys``).

        Best source first, the same order as when it is charged: the running
        totals the workflow reports, then per-task charges from AsyncFlow
        telemetry (finished tasks plus the elapsed share of running ones), then
        the resources it holds × elapsed time (CPU / GPU hours).  A dimension
        with no source is absent.

        The workflow's own figure comes first because it knows what it spent,
        and because a workflow must not be cancelled on one source and charged
        on another.
        """
        out: dict[str, float] = {}
        task_level = inst.wf_id in self._task_level
        charged = self._task_usage.get(inst.wf_id, {})
        live: dict[str, float] = {}
        if task_level:
            for t in self._active_tasks.values():
                if t.get("wf_id") != inst.wf_id:
                    continue
                start = t.get("start_time")
                if not isinstance(start, (int, float)) or not 0 < start <= now:
                    continue
                hours = (now - start) / 3600.0
                res = t.get("resources") or {}
                for key, field_ in (("cpu_hours", "cpus"), ("gpu_hours", "gpus")):
                    live[key] = live.get(key, 0.0) + float(res.get(field_, 0.0)) * hours
        metrics = inst.last_report.metrics if inst.last_report is not None else None
        metrics = metrics or {}
        for key in inst.spending_limit if keys is None else keys:
            if (amount := _reported_amount(metrics.get(key))) is not None:
                inst.reported_spend[key] = amount
                out[key] = amount
            elif task_level and key in ("cpu_hours", "gpu_hours"):
                out[key] = charged.get(key, 0.0) + live.get(key, 0.0)
            elif key in inst.charge_rate:
                # No usable amount in the latest report: the resources it holds
                # x the time it has run, as for a workflow that reports nothing.
                out[key] = inst.charge_rate[key] * inst.run_seconds() / 3600.0
                if key in inst.reported_spend:
                    _warn_once(
                        inst.wf_id,
                        f"spend:{key}",
                        f"no usable {key} in the latest report — "
                        f"estimating from the resources it holds",
                    )
            elif key in inst.reported_spend:
                # No estimate exists for this dimension (llm_tokens and other
                # reported-only ones have no charge rate), so without this the
                # limit could not be checked at all.  Hold what it last
                # reported rather than treating it as nothing spent.
                out[key] = inst.reported_spend[key]
                _warn_once(
                    inst.wf_id,
                    f"spend:{key}",
                    f"no usable {key} in the latest report and no way to estimate it"
                    f" — holding the last reported {inst.reported_spend[key]}",
                )
        return out

    def _wf_spend(self, now: float) -> dict[str, dict[str, float]]:
        """Spending so far of every running workflow (``obs["wf_spend"]``).

        Dimensions: CPU and GPU hours, the campaign's limits, and the
        workflow's own limit; one with no source is absent.
        """
        base = {"cpu_hours", "gpu_hours", *self._allocator.limits(self.name)}
        out: dict[str, dict[str, float]] = {}
        for wf_id, inst in self._active.items():
            keys = base | set(inst.spending_limit)
            keys.discard("wall_hours")
            out[wf_id] = self._spent_so_far(inst, now, keys)
        return out

    def _note_peak_use(self, inst: _WorkflowInstance) -> None:
        """Remember the most CPUs / GPUs the workflow has used at once."""
        for key, val in self._in_use(inst).items():
            if val > inst.peak_use.get(key, 0.0):
                inst.peak_use[key] = val

    def _in_use(self, inst: _WorkflowInstance) -> dict[str, float]:
        """Resources a running workflow uses now: its running tasks' requested
        resources (AsyncFlow telemetry), else what it reports as
        cpus_in_use / gpus_in_use.  A key with neither is absent."""
        out: dict[str, float] = {}
        if inst.wf_id in self._task_level:
            for t in self._active_tasks.values():
                if t.get("wf_id") != inst.wf_id:
                    continue
                res = t.get("resources") or {}
                for key in RESOURCE_KEYS:
                    out[key] = out.get(key, 0.0) + float(res.get(key, 0.0))
            return out
        metrics = inst.last_report.metrics if inst.last_report is not None else None
        for key in RESOURCE_KEYS:
            val = _reported_amount((metrics or {}).get(f"{key}_in_use"))
            if val is not None:
                out[key] = val
        return out
