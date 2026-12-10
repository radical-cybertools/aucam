"""WorkflowReporter: mid-run telemetry channel from workflow to CM."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .types import CampaignDecision

logger = logging.getLogger(__name__)


@dataclass
class WorkflowReport:
    """Snapshot emitted by a running workflow.

    `score` is the primary payload: a scalar float for simple policies, or a
    dict for richer data (e.g. {"loss": 0.23, "energy": -142.7, "converged": False}).
    `metrics` carries supplementary telemetry (timing, resource usage, etc.).
    """

    wf_id: str
    score: Any  # float, dict, numpy array, custom object — anything the workflow produces
    metrics: dict = field(default_factory=dict)
    emitted_at: float = field(default_factory=time.time)
    iteration: int = 0
    # Final report of a command-line program (aucam-report done): it has
    # finished with this exit code.  Lets a restarted AuCaM finish a workflow
    # it adopted (R1), whose task it no longer has a handle to.
    done: bool = False
    returncode: int | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], wf_id: str = "?") -> WorkflowReport:
        """A report from stored data (Redis JSON, Dragon), cleaned.

        Unknown keys are ignored with a warning (a newer client may add some);
        the fields are cleaned as in clean_report().
        """
        known = {f.name for f in fields(cls)}
        extra = sorted(str(k) for k in data if k not in known)
        if extra:
            _warn_once(wf_id, "keys", f"unknown report keys ignored: {extra}")
        report = cls(wf_id=str(data.get("wf_id") or wf_id), score=data.get("score"))
        for name in known - {"wf_id", "score"}:
            if name in data:
                setattr(report, name, data[name])
        return clean_report(report)


# Metrics AuCaM reads as numbers or names; a wrong type would otherwise reach
# float() / str methods in the policy cycle.
_NUMERIC_METRICS = (
    "cpu_seconds",
    "gpu_seconds",
    "cpu_hours",
    "gpu_hours",
    # AuCaM reads these to cancel a workflow using more than it was given.
    # _in_use() already ignores a bad value, but silently: without cleaning
    # them here, a workflow reporting cpus_in_use="two" simply stops being
    # checked, with nothing in the log to say so.
    "cpus_in_use",
    "gpus_in_use",
)
_NAME_METRICS = ("node_id", "node")

_warned: set[tuple[str, str]] = set()


def _warn_once(wf_id: str, what: str, message: str) -> None:
    key = (wf_id, what)
    if key in _warned:
        return
    if len(_warned) > 10_000:  # long campaigns: forget old workflows
        _warned.clear()
    _warned.add(key)
    logger.warning("[REPORT] %s: %s", wf_id, message)


def _note_once(wf_id: str, what: str, message: str) -> None:
    """Like _warn_once, for a value that was usable once converted.

    No warning: a numeric string is a number and an integer node id is a
    usable name, so these are not the workflow's mistake to fix.  Logged at
    debug level so a run with -v shows every change made to a report.
    """
    key = (wf_id, f"note:{what}")
    if key in _warned:
        return
    if len(_warned) > 10_000:
        _warned.clear()
    _warned.add(key)
    logger.debug("[REPORT] %s: %s", wf_id, message)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def clean_report(report: WorkflowReport, problems: list[str] | None = None) -> WorkflowReport:
    """Make a report safe for AuCaM to read; fix it in place and return it.

    ``problems`` collects the name of every field whose value had to be
    dropped or replaced, so the caller can count them per workflow type and
    show them in the campaign summary (a user who never reads the log would
    otherwise not know a workflow is misreporting).  Silent conversions are
    not problems: the value survived.

    A report comes from workflow code or another program, so any field may
    have a wrong type.  Wrong values are dropped or replaced with a warning
    (once per workflow and field) instead of failing later:

    - ``metrics`` not a dict -> ``{}``; known numeric metrics (cpu_seconds,
      cpu_hours, ...) that are not finite numbers are dropped (numeric
      strings become floats); ``node_id`` / ``node`` become strings
    - ``emitted_at`` not a finite number -> the time it is read
    - ``iteration`` not an integer -> 0
    - ``returncode`` not an integer -> None; ``done`` -> bool
    """
    wf = str(report.wf_id)
    report.wf_id = wf
    found = problems if problems is not None else []
    if not isinstance(report.metrics, dict):
        if report.metrics is not None:
            found.append("metrics")
            _warn_once(wf, "metrics", f"metrics is {type(report.metrics).__name__}, not a dict")
        report.metrics = {}
    else:
        metrics = dict(report.metrics)
        for key in _NUMERIC_METRICS:
            if key in metrics and metrics[key] is not None:
                number = _finite(metrics[key])
                if number is None:
                    found.append(key)
                    _warn_once(wf, key, f"metric {key}={metrics[key]!r} is not a number — ignored")
                    del metrics[key]
                else:
                    if not isinstance(metrics[key], (int, float)):
                        _note_once(
                            wf, key, f"metric {key}={metrics[key]!r} read as the number {number}"
                        )
                    metrics[key] = number
        for key in _NAME_METRICS:
            value = metrics.get(key)
            if value is not None and not isinstance(value, str):
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    _note_once(wf, key, f"metric {key}={value!r} read as the name {str(value)!r}")
                    metrics[key] = str(value)
                else:
                    found.append(key)
                    _warn_once(wf, key, f"metric {key}={value!r} is not a name — ignored")
                    del metrics[key]
        report.metrics = metrics
    emitted = _finite(report.emitted_at)
    if emitted is None:
        found.append("emitted_at")
        _warn_once(wf, "emitted_at", f"emitted_at={report.emitted_at!r} is not a time — using now")
        emitted = time.time()
    report.emitted_at = emitted
    iteration = report.iteration
    if isinstance(iteration, bool) or not isinstance(iteration, int):
        number = _finite(iteration)
        if number is None or number != int(number):
            found.append("iteration")
            _warn_once(wf, "iteration", f"iteration={iteration!r} is not an integer — using 0")
            report.iteration = 0
        else:
            _note_once(wf, "iteration", f"iteration={iteration!r} read as {int(number)}")
            report.iteration = int(number)
    rc = report.returncode
    if rc is not None and (isinstance(rc, bool) or not isinstance(rc, int)):
        number = _finite(rc)
        report.returncode = int(number) if number is not None and number == int(number) else None
        if report.returncode is None:
            found.append("returncode")
            _warn_once(wf, "returncode", f"returncode={rc!r} is not an integer — ignored")
    report.done = bool(report.done)
    return report


@dataclass(frozen=True)
class Message:
    """A message the controller sent to a running workflow (``WorkflowMessage``).

    ``seq`` increases by one per message sent to this workflow; ``payload`` is
    whatever the controller sent (JSON: numbers, strings, lists, dicts).
    """

    name: str
    payload: Any = None
    seq: int = 0
    sent_at: float = 0.0

    @classmethod
    def from_dict(cls, d: dict) -> Message:
        return cls(
            name=str(d.get("name", "")),
            payload=d.get("payload"),
            seq=int(d.get("seq", 0)),
            sent_at=float(d.get("sent_at", 0.0)),
        )


def unread(stored: list | None, cursor: int) -> tuple[list[Message], int]:
    """Messages in ``stored`` (dicts, oldest first) newer than ``cursor``, and the new cursor."""
    new = [Message.from_dict(m) for m in (stored or []) if int(m.get("seq", 0)) > cursor]
    return new, max([cursor] + [m.seq for m in new])


class WorkflowReporter(ABC):
    """Injected into a block function so it can stream scores and receive signals."""

    @property
    def wf_id(self) -> str:
        return self._wf_id  # type: ignore[attr-defined]

    @abstractmethod
    async def emit(
        self,
        *,
        score: Any = None,
        metrics: dict | None = None,
        iteration: int = 0,
    ) -> None:
        """Push a score/metrics snapshot to the CM."""
        ...

    @abstractmethod
    async def poll(self) -> CampaignDecision | None:
        """Non-blocking check for a pending CM signal.

        Consumes and returns the signal if one is waiting, or returns None.
        The workflow should call this at the start of each iteration and act
        on CampaignDecision.PAUSE by checkpointing then calling wait_for_resume(),
        and on CampaignDecision.CANCEL by saving what it needs and returning
        (it then has its type's cancel_grace_s before AuCaM cancels it).
        """
        ...

    async def messages(self) -> list[Message]:
        """Messages the controller sent since the last call, oldest first.

        Non-blocking; returns [] when there are none.  Call it where the
        workflow can act on them, e.g. at the start of each iteration.  A
        reporter that does not support messages always returns [].
        """
        return []

    async def wait_for_resume(self) -> CampaignDecision:
        """Block until the CM sends RESUME or CANCEL; return which one.

        A paused workflow that gets CANCEL should save what it needs and return.
        Yields to the event loop every 50 ms so the policy cycle can run.
        Subclasses may override for a backend-native wait (e.g. Redis BLPOP).
        Only meaningful after poll() returned PAUSE.
        """
        from .types import CampaignDecision  # noqa: PLC0415

        while True:
            sig = await self.poll()
            if sig in (CampaignDecision.RESUME, CampaignDecision.CANCEL):
                return sig
            await asyncio.sleep(0.05)


class LocalDictReporter(WorkflowReporter):
    """In-process reporter backed by shared dicts — for tests and local runs."""

    def __init__(
        self,
        wf_id: str,
        store: dict[str, WorkflowReport],
        signals: dict[str, Any],
        messages: dict[str, list] | None = None,
    ) -> None:
        self._wf_id = wf_id
        self._store = store
        self._signals = signals
        self._messages = messages if messages is not None else {}

    async def emit(
        self,
        *,
        score: Any = None,
        metrics: dict | None = None,
        iteration: int = 0,
    ) -> None:
        self._store[self._wf_id] = WorkflowReport(
            wf_id=self._wf_id,
            score=score,
            metrics=metrics or {},
            emitted_at=time.time(),
            iteration=iteration,
        )

    async def poll(self) -> CampaignDecision | None:
        return self._signals.pop(self._wf_id, None)

    async def messages(self) -> list[Message]:
        # Same process and loop as AuCaM: take the whole list.
        return [Message.from_dict(m) for m in self._messages.pop(self._wf_id, [])]
