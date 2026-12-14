"""CampaignManager: runs one campaign and returns its outcome."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from .budget import BudgetAllocator
from .campaign import _CampaignInstance
from .spec import CampaignSpec
from .summary import format_campaign_summary
from .types import CampaignOutcome

logger = logging.getLogger(__name__)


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
        path.write_text(format_campaign_summary(outcome))
    except OSError as exc:
        logger.warning("[CM] %s: could not write the summary to %s: %s", spec.name, path, exc)
        return
    logger.info("[CM] %s: summary written to %s", spec.name, path)


class CampaignManager:
    """
    Runs one campaign and returns its outcome::

        cm = CampaignManager()
        outcome = asyncio.run(cm.run(spec))
        print(outcome.exit_reason, outcome.completed, outcome.spent)

    An agent or a script that plans campaigns calls ``run()`` again with the
    next spec; one ``run()`` at a time.

    For Dragon on HPC, pass the pre-started backend; it is reused across runs
    and not shut down by AuCaM::

        backend = await DragonExecutionBackend()
        cm = CampaignManager(backend=backend)

    ``backend`` may also be a list of named backends, which become the routes
    of the one engine AuCaM creates: the first is the default, and a task picks
    another by name (``flow.function_task(fn, backend="local")``).  A Python
    workflow that declares ``flow`` gets that engine, so its tasks can use
    every route; AuCaM does not shut these backends down either::

        cm = CampaignManager(backend=[compute, local])

    ``flow`` goes one step further and hands AuCaM an engine that is already
    running.  AuCaM then uses it and **does not shut it down**, exactly as it
    leaves a ``backend`` it was given to its owner — the caller created it, so
    the caller ends it.  That is what a long-lived service alongside the
    campaign needs: a backend's task-state callback is a single slot
    (``rhapsody.backends.base.register_callback`` assigns ``_callback_func``),
    so a second engine over the same backend would silently take this one's
    task events, and AuCaM's charging and telemetry read exactly those::

        flow = await WorkflowEngine.create(backend=backend)
        service = await my_service.start(flow)     # outlives the campaign
        cm = CampaignManager(backend=backend, flow=flow)

    Telemetry stays the caller's business for an engine AuCaM did not create:
    ``enable_telemetry`` is ignored with ``flow``, because starting a
    collector on somebody else's engine and stopping it at the end of a
    campaign it also did not own is not AuCaM's to do.

    By default ``run()`` handles SIGTERM / SIGINT itself.  A host that embeds
    AuCaM and owns its own shutdown passes ``install_signal_handlers=False``
    and calls :meth:`stop` instead.  Either way ``run()`` puts back the
    handlers the host had for those signals when it returns.
    """

    def __init__(
        self,
        backend: Any | list[Any] = None,
        enable_telemetry: bool = False,
        telemetry_checkpoint_dir: str | None = None,
        flow: Any = None,
        install_signal_handlers: bool = True,
    ) -> None:
        self._backend = backend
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

        Creates the AsyncFlow WorkflowEngine (and a local RHAPSODY backend if
        none was given), runs the campaign, and shuts the engine down.  With an
        engine given to ``CampaignManager(flow=...)`` it runs on that one and
        leaves it running, as it leaves a given ``backend`` alone.  On
        SIGTERM / SIGINT (unless ``install_signal_handlers=False``) or on
        :meth:`stop`, the campaign shuts down gracefully and the outcome has
        ``exit_reason="signal"``.
        """
        if self._running:
            raise RuntimeError("CampaignManager runs one campaign at a time")
        self._running = True
        self._signalled = False
        # Before anything else: AsyncFlow's WorkflowEngine installs handlers of
        # its own, so the host's are gone by the time AuCaM would see them.
        host_handlers = self._snapshot_signal_handlers()

        from radical.asyncflow import WorkflowEngine
        from rhapsody.backends.execution.concurrent import ConcurrentExecutionBackend

        # An engine we were handed is the caller's, start to finish: we neither
        # build one nor shut it down, and the `finally` below reads the same
        # flag so the two halves cannot drift apart.
        owns_flow = self._flow is None
        if owns_flow:
            backend = (
                self._backend if self._backend is not None else await ConcurrentExecutionBackend()
            )
            flow = await WorkflowEngine.create(backend=backend)
            logger.info("[CM] WorkflowEngine ready")
        else:
            flow = self._flow
            logger.info("[CM] running on the engine the caller gave us; it stays up afterwards")
        try:
            telemetry = None
            # `and owns_flow` is OURS: telemetry on an engine the caller handed us
            # is the caller's business. Upstream's half is keeping the manager that
            # start_telemetry RETURNS, rather than reading `flow._telemetry` (M2).
            if self._enable_telemetry and owns_flow:
                telemetry = await flow.start_telemetry(
                    checkpoint_path=self._telemetry_checkpoint_dir,
                    resource_poll_interval=1.0,
                )
                logger.info("[CM] asyncflow telemetry started")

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
            installed = self._install_signal_handlers() if self._install_handlers else []
            try:
                await task
            except asyncio.CancelledError:
                if not self._signalled:
                    raise  # run() itself was cancelled: propagate
                logger.info("[CM] %s: stopped by signal", spec.name)
            finally:
                self._remove_signal_handlers(installed)

            outcome = self._outcome(
                spec, inst, time.monotonic() - start, allocator.close(spec.name)
            )
            _write_summary(spec, outcome)
            logger.info("[CM] %s: complete (exit=%s)", spec.name, outcome.exit_reason)
            return outcome
        finally:
            # OURS: an engine the caller handed us is neither stopped nor shut
            # down here. Upstream's "always shut the engine down" is right for an
            # engine AuCaM created and wrong for one it borrowed, so the guard
            # wraps it rather than being dropped. Inside it, upstream's shape:
            # a telemetry stop that raises must not skip the engine shutdown.
            if owns_flow:
                try:
                    if telemetry is not None:
                        await telemetry.stop()
                        logger.info("[CM] asyncflow telemetry stopped")
                except Exception:
                    logger.warning("[CM] stopping asyncflow telemetry failed", exc_info=True)
                finally:
                    # Always shut it down, or its threads keep the process alive.
                    await flow.shutdown(skip_execution_backend=self._backend is not None)
                logger.info("[CM] WorkflowEngine shut down")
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
        if self._task is not None and not self._task.done():
            self._signalled = True
            self._task.cancel()

    # ── Internals ──────────────────────────────────────────────────────────────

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
        # The goal is reached when all declared goals were satisfied, or when the
        # controller's own goal check (e.g. goal_type / goal_n) is met.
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
            summary=ctrl.get_summary() if hasattr(ctrl, "get_summary") else {},
            budget_cancels=getattr(inst, "budget_cancels", 0),
            resource_cancels=getattr(inst, "resource_cancels", 0),
            unfit_dropped=getattr(inst, "unfit_dropped", 0),
            controller_errors=getattr(inst, "controller_errors", 0),
            cycle_errors=getattr(inst, "cycle_errors", 0),
            messages_sent=getattr(inst, "messages_sent", 0),
            report_issues=getattr(inst, "report_issues", {}),
            goals_without_data=getattr(inst, "goals_without_data", {}),
            failure_examples=getattr(inst, "failure_examples", {}),
            model_usage=getattr(inst, "model_usage", {}),
            goals=list(getattr(inst, "goals", [])),
        )

    def _snapshot_signal_handlers(self) -> dict[signal.Signals, tuple | None]:
        """What is registered for SIGTERM / SIGINT as run() begins, so that
        run() can put it back: both AsyncFlow's engine and AuCaM itself
        replace these, and the host's own handling would otherwise be lost
        for good by having called run() at all.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return {}
        return {sig: _registered_handler(loop, sig) for sig in (signal.SIGTERM, signal.SIGINT)}

    def _restore_signal_handlers(self, snapshot: dict[signal.Signals, tuple | None]) -> None:
        """Put back what _snapshot_signal_handlers saw, removing the handler in
        place of one the host did not have (by then it is a shut-down engine's).
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        for sig, previous in snapshot.items():
            with suppress(NotImplementedError, OSError, RuntimeError, ValueError):
                if previous is None:
                    loop.remove_signal_handler(sig)
                else:
                    callback, args = previous
                    loop.add_signal_handler(sig, callback, *args)

    def _install_signal_handlers(self) -> list[signal.Signals]:
        """On SIGTERM / SIGINT, stop the campaign gracefully."""
        loop = asyncio.get_running_loop()
        installed = []
        for sig in (signal.SIGTERM, signal.SIGINT):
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
