"""CampaignManager: runs one campaign and returns its outcome."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from . import _asyncflow
from .budget import BudgetAllocator
from .campaign import _CampaignInstance
from .spec import CampaignSpec
from .summary import format_campaign_summary
from .types import CampaignOutcome

logger = logging.getLogger(__name__)

# The signals AuCaM handles during a run (install_signal_handlers).
_SIGNALS = (signal.SIGTERM, signal.SIGINT)


def _registered_handler(loop: asyncio.AbstractEventLoop, sig: signal.Signals):
    """The callback and args already registered with `loop` for `sig`.

    asyncio has no getter for this, so it reads the loop's own bookkeeping;
    returns None where that is not available, and the handler is then left
    as it was before: dropped.
    """
    handlers = getattr(loop, "_signal_handlers", None)
    handle = handlers.get(sig) if isinstance(handlers, dict) else None
    callback = getattr(handle, "_callback", None)
    if callback is None:
        return None
    return callback, tuple(getattr(handle, "_args", ()) or ())


def _write_summary(spec: CampaignSpec, outcome: CampaignOutcome) -> None:
    """Write the campaign's summary to ``spec.summary_path``, if it has one.

    Never raises: a campaign that did its work is not failed by a full disk
    or a read-only directory at the very end, so a problem here is a warning.
    """
    if not spec.summary_path:
        return
    path = Path(spec.summary_path)
    if path.is_dir() or str(spec.summary_path).endswith(("/", os.sep)):
        path = path / f"{spec.name}_summary.txt"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(format_campaign_summary(outcome), encoding="utf-8")
    except Exception as exc:
        logger.warning(
            "[CM] %s: could not write the summary to %s: %s: %s",
            spec.name,
            path,
            type(exc).__name__,
            exc,
        )
        return
    logger.info("[CM] %s: summary written to %s", spec.name, path)


class CampaignManager:
    """
    Runs one campaign on an AsyncFlow engine and returns its outcome::

        flow = await WorkflowEngine.create(backend=[cpu_backend, gpu_backend])
        try:
            outcome = await CampaignManager(flow).run(spec)
        finally:
            await flow.shutdown()

    The engine is the caller's: it is created with the backends the campaign
    needs, its first backend is the default for tasks that name none, and
    AuCaM never shuts it down.  A workflow type that routes tasks to other
    backends names them in ``WorkflowConfig.backends``, and ``run()`` raises
    ``ValueError`` before anything starts if the engine lacks one.

    An agent or a script that plans campaigns calls ``run()`` again with the
    next spec; one ``run()`` at a time.

    By default ``run()`` handles SIGTERM / SIGINT itself, and puts back the
    handlers it found when it returns.  With ``install_signal_handlers=False``
    it leaves them alone, and the host calls :meth:`stop`.  Creating the engine
    installs handlers that shut it down, so such a host sets its own with
    ``loop.add_signal_handler`` *after* creating the engine.

    Telemetry belongs to the engine, so it belongs to whoever created it.  If
    the driver has already started it, ``run()`` uses it and leaves it running.
    ``enable_telemetry=True`` starts telemetry for each run only when the engine
    has none, and stops afterwards only what it started itself.
    """

    def __init__(
        self,
        flow: Any,
        enable_telemetry: bool = False,
        telemetry_checkpoint_dir: str | None = None,
        install_signal_handlers: bool = True,
    ) -> None:
        _asyncflow.check_engine(flow)
        self._flow = flow
        self._install_handlers = install_signal_handlers
        self._enable_telemetry = enable_telemetry
        self._telemetry_checkpoint_dir = telemetry_checkpoint_dir
        self._running = False
        self._signalled = False
        # The running campaign and its task (None between runs).
        self._instance: _CampaignInstance | None = None
        self._task: asyncio.Task | None = None

    async def run(self, spec: CampaignSpec) -> CampaignOutcome:
        """Run the campaign until it ends and return its :class:`CampaignOutcome`.

        On SIGTERM / SIGINT (unless ``install_signal_handlers=False``) or on
        :meth:`stop`, the campaign shuts down gracefully and the outcome has
        ``exit_reason="signal"``.  If the engine is shut down under the
        campaign, it ends with ``"engine_shutdown"``.
        """
        if self._running:
            raise RuntimeError("CampaignManager runs one campaign at a time")
        flow = self._flow
        self._check_flow(flow, spec)
        self._running = True
        self._signalled = False
        host_handlers = self._snapshot_signal_handlers() if self._install_handlers else {}
        telemetry = _asyncflow.telemetry(flow)
        started_here = False
        try:
            if telemetry is not None:
                logger.info("[CM] using the telemetry already started on the engine")
            elif self._enable_telemetry:
                telemetry = await _asyncflow.start_telemetry(
                    flow,
                    checkpoint_path=self._telemetry_checkpoint_dir,
                    poll_interval_s=1.0,
                )
                started_here = telemetry is not None
                if started_here:
                    logger.info("[CM] engine telemetry started")
            if telemetry is None:
                logger.warning(
                    "[CM] %s: no engine telemetry. max_waiting_tasks is inactive "
                    "(no task counts), so max_concurrent_workflows alone bounds what "
                    "runs, and resources are learned only from workflows that report "
                    "cpus_in_use / gpus_in_use. Spending is charged from what workflows "
                    "report, else the rate from cost_rate or resources x run time. Start "
                    "telemetry on the engine, or pass enable_telemetry=True, for the "
                    "measured figures.",
                    spec.name,
                )

            allocator = BudgetAllocator()
            inst = _CampaignInstance(
                spec=spec,
                allocator=allocator,
                flow=flow,
                telemetry=telemetry,
                telemetry_dir=self._telemetry_checkpoint_dir,
            )
            self._instance = inst
            start = time.monotonic()
            task = asyncio.create_task(inst.run(), name=f"campaign-{spec.name}")
            self._task = task
            if self._signalled:
                task.cancel()  # stop() was called while telemetry was starting
            installed = self._install_signal_handlers() if self._install_handlers else []
            try:
                await task
            except asyncio.CancelledError:
                if not self._signalled:
                    raise  # run() itself was cancelled: propagate
                if inst._exit_reason == "signal":
                    logger.info("[CM] %s: stopped by signal", spec.name)
                elif inst._exit_reason == "unknown":
                    # stop() landed before the campaign had started enough to
                    # name a reason of its own: it still stopped by signal.
                    inst._exit_reason = "signal"
                    logger.info("[CM] %s: stopped by signal before it started", spec.name)
                else:
                    logger.info("[CM] %s: signal received while it was ending", spec.name)
            finally:
                self._remove_signal_handlers(installed)
                inst.stop_listening()

            outcome = self._outcome(
                spec, inst, time.monotonic() - start, allocator.close(spec.name)
            )
            _write_summary(spec, outcome)
            logger.info("[CM] %s: complete (exit=%s)", spec.name, outcome.exit_reason)
            return outcome
        finally:
            try:
                # Only what AuCaM started is AuCaM's to stop.
                if started_here and telemetry is not None:
                    await _asyncflow.stop_telemetry(telemetry)
                    logger.info("[CM] asyncflow telemetry stopped")
            except Exception:
                logger.warning("[CM] stopping asyncflow telemetry failed", exc_info=True)
            finally:
                self._instance = None
                self._task = None
                self._running = False
                self._restore_signal_handlers(host_handlers)

    def stop(self) -> None:
        """Stop the running campaign gracefully, as SIGTERM does.

        Running workflows are cancelled, a final checkpoint is written, and
        ``run()`` returns the outcome with ``exit_reason="signal"``.  No-op
        when no campaign is running.
        """
        if self._running and self._task is None:
            self._signalled = True  # run() is still starting: it stops once it can
        elif self._task is not None and not self._task.done():
            self._signalled = True
            self._task.cancel()

    # ── Internals ──────────────────────────────────────────────────────────────

    @staticmethod
    def _check_flow(flow: Any, spec: CampaignSpec) -> None:
        """Refuse an engine that cannot run ``spec``, before anything starts."""
        if _asyncflow.is_shut_down(flow):
            raise RuntimeError("the AsyncFlow engine has been shut down; create a new one")
        loop = _asyncflow.event_loop(flow)
        if loop is not None and loop is not asyncio.get_running_loop():
            raise RuntimeError(
                "the AsyncFlow engine belongs to another event loop: create it in the "
                "coroutine that calls CampaignManager.run()"
            )
        problems = [
            f"workflow {wfc.name!r}: {problem}"
            for wfc in spec.workflows
            for problem in _asyncflow.backend_problems(flow, wfc.backends)
        ]
        if problems:
            raise ValueError("; ".join(problems))

    @staticmethod
    def _outcome(
        spec: CampaignSpec, inst: _CampaignInstance, elapsed_s: float, spent: dict[str, float]
    ) -> CampaignOutcome:
        ctrl = spec.controller

        def counts(attr: str) -> dict[str, int]:
            # A controller that skips CampaignController.__init__, or reuses the
            # name for something else, has no per-type counters.
            value = getattr(ctrl, attr, None)
            return dict(value) if isinstance(value, dict) else {}

        try:
            goal_check = bool(ctrl.is_goal_reached())
        except AttributeError:  # same: no goal_type / goal_n attributes
            goal_check = False
        except Exception:
            # The campaign's work is done: an error here must not lose its outcome.
            logger.warning("[CM] %s: is_goal_reached() raised", spec.name, exc_info=True)
            goal_check = False
        summary: dict = {}
        try:
            if hasattr(ctrl, "get_summary"):
                summary = ctrl.get_summary()
        except Exception:
            logger.warning(
                "[CM] %s: get_summary() raised — the outcome has no summary",
                spec.name,
                exc_info=True,
            )
        # The goal is reached when all declared goals were satisfied, or when the
        # controller's own goal check (e.g. goal_type / goal_n) is met with no
        # declared goal left unmet.
        goal_check = goal_check and not getattr(inst, "goals_unmet", [])
        return CampaignOutcome(
            campaign_name=spec.name,
            completed=counts("completed"),
            cancelled=counts("cancelled"),
            failed=counts("failed"),
            finished=counts("finished"),
            elapsed_s=elapsed_s,
            goal_reached=inst.exit_reason == "goals_satisfied" or goal_check,
            exit_reason=inst.exit_reason,
            spent=spent,
            summary=summary,
            budget_cancels=getattr(inst, "budget_cancels", 0),
            unfit_dropped=getattr(inst, "unfit_dropped", 0),
            controller_errors=getattr(inst, "controller_errors", 0),
            report_issues=getattr(inst, "report_issues", {}),
            goals_without_data=getattr(inst, "goals_without_data", {}),
            failure_examples=getattr(inst, "failure_examples", {}),
            model_usage=getattr(inst, "model_usage", {}),
            goals=list(getattr(inst, "goals", [])),
            quarantined=dict(getattr(inst, "quarantined", {})),
            stranded=dict(getattr(inst, "stranded", {})),
            quarantine_dropped=getattr(inst, "quarantine_dropped", 0),
            uncharged=dict(getattr(inst, "uncharged", {})),
            stop_reasons=dict(getattr(inst, "stop_reasons", {})),
        )

    @staticmethod
    def _snapshot_signal_handlers() -> dict[signal.Signals, tuple[tuple | None, Any]]:
        """Who handles each signal as run() begins: the callback on the event
        loop (``loop.add_signal_handler``), if any, and the process's handler
        (``signal.signal``).  AuCaM replaces these, and the host's own handling
        would otherwise be lost for good by having called run() at all.

        Empty off the main thread, where AuCaM installs none.
        """
        if threading.current_thread() is not threading.main_thread():
            return {}
        loop = asyncio.get_running_loop()
        return {sig: (_registered_handler(loop, sig), signal.getsignal(sig)) for sig in _SIGNALS}

    @staticmethod
    def _restore_signal_handlers(
        snapshot: dict[signal.Signals, tuple[tuple | None, Any]],
    ) -> None:
        """Put back what _snapshot_signal_handlers saw."""
        loop = asyncio.get_running_loop()
        for sig, (on_loop, process_handler) in snapshot.items():
            with suppress(NotImplementedError, OSError, RuntimeError, ValueError):
                if on_loop is not None:
                    callback, args = on_loop
                    loop.add_signal_handler(sig, callback, *args)
                else:
                    loop.remove_signal_handler(sig)
                # Both of these change the process's handler, so the host's
                # goes back after them.
                if process_handler is not None:  # None: not set from Python
                    signal.signal(sig, process_handler)

    def _install_signal_handlers(self) -> list[signal.Signals]:
        """On SIGTERM / SIGINT, stop the campaign gracefully."""
        loop = asyncio.get_running_loop()
        installed = []
        for sig in _SIGNALS:
            try:
                loop.add_signal_handler(sig, self.stop)
                installed.append(sig)
            except (NotImplementedError, OSError, RuntimeError, ValueError):
                pass
        return installed

    @staticmethod
    def _remove_signal_handlers(installed: list[signal.Signals]) -> None:
        loop = asyncio.get_running_loop()
        for sig in installed:
            loop.remove_signal_handler(sig)
