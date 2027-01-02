"""Campaign checkpoint: serializable state written after each policy cycle.

Only serializable state lives here — queue, active workflow metadata, counters,
and spent budget.  The CampaignSpec (which carries callables and the controller
object) is NOT serialized; the caller must pass the same spec again on recovery.

Atomic write strategy: write to <path>.tmp then os.replace() to <path>.
os.replace() is atomic on POSIX (rename(2)) so a partial write is never
visible to the reader.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from .data_backend import _json_default

logger = logging.getLogger(__name__)

CHECKPOINT_VERSION = 1

# Exit reasons of a campaign that ended on its own.  Its final checkpoint is
# marked finished, and the next run with the same name starts fresh instead of
# restoring it.  "signal" and "external" (killed, crashed, cancelled by
# the caller) leave it resumable.
FINISHED_EXIT_REASONS = frozenset(
    {"goals_satisfied", "controller_terminate", "campaign_idle", "spending_limit"}
)


def known_fields(cls: type, data: dict[str, Any], what: str = "") -> dict[str, Any]:
    """``data`` without keys ``cls`` (a dataclass) has no field for.

    A checkpoint from another AuCaM version can carry fields this one does
    not know; they are dropped with a warning instead of failing ``cls(**data)``.
    """
    names = {f.name for f in fields(cls)}
    extra = sorted(k for k in data if k not in names)
    if extra:
        logger.warning("[CKPT] %s: unknown fields ignored: %s", what or cls.__name__, extra)
    return {k: v for k, v in data.items() if k in names}


@dataclass
class ActiveWorkflowRecord:
    """Metadata for one workflow that was running when the checkpoint was written."""

    wf_id: str
    workflow_type: str
    started_at: float
    # The request it was launched from, so a re-run keeps its own limit,
    # resources and ranges.
    request: QueuedRequestRecord | None = None
    # Its allocation, and its spending so far: charged on restart if the
    # workflow cannot be adopted, so lost work is not lost spending.
    spending_limit: dict[str, float] = field(default_factory=dict)
    resources: dict[str, float] = field(default_factory=dict)
    spent_so_far: dict[str, float] = field(default_factory=dict)


@dataclass
class QueuedRequestRecord:
    """Serializable snapshot of one queued LaunchRequest."""

    workflow_type: str
    priority: str  # LaunchPriority.value
    enqueued_at: float
    context: dict
    requester: str
    # The request's own amounts (None: the scheduler decides).
    spending_limit: dict | None = None
    resources: dict | None = None
    exact: bool = False  # LaunchRequest.exact


class SavedRecord:
    """A dataclass record as a dict and as JSON, kept until the record changes.

    The allocation history has one for every workflow that ever finished, and is
    read and saved in every policy cycle, while ``changing`` -- the only fields
    that change -- move for few of them.
    """

    __slots__ = ("_changing", "_data", "_line", "_record", "_values")

    def __init__(self, record: Any, changing: tuple[str, ...]) -> None:
        self._record, self._changing = record, changing
        self._values: tuple | None = None
        self._data: dict[str, Any] = {}
        self._line: str | None = None

    def data(self) -> dict[str, Any]:
        values = tuple(getattr(self._record, name) for name in self._changing)
        if values != self._values:
            self._values, self._line = values, None
            self._data = asdict(self._record)
        return self._data

    def line(self) -> str:
        data = self.data()
        if self._line is None:
            self._line = json.dumps(data, default=_json_default)
        return self._line


class SavedRecords(list):
    """Records as dicts, with the JSON of each in ``lines`` (None: not known)."""

    lines: list[str] | None = None

    @classmethod
    def of(cls, records: list[SavedRecord]) -> SavedRecords:
        out = cls(r.data() for r in records)
        out.lines = [r.line() for r in records]
        return out


@dataclass
class CampaignCheckpoint:
    """Snapshot of a campaign's mutable runtime state."""

    campaign_name: str
    written_at: float = field(default_factory=time.time)
    version: int = CHECKPOINT_VERSION

    # Queue state
    queue: list[QueuedRequestRecord] = field(default_factory=list)

    # Active workflows at checkpoint time
    active: list[ActiveWorkflowRecord] = field(default_factory=list)

    # wf_ids, of those in ``active``, that were paused (PAUSE signal sent, RESUME
    # not yet sent): a restart that follows one goes on waiting for its RESUME
    paused_wf_ids: list[str] = field(default_factory=list)

    # DAG dependency unlock state: target workflow types whose lock was already
    # released by a successful source completion.  Restored before re-pushing
    # queued requests so enqueue() admits them immediately on recovery.
    dep_satisfied: list[str] = field(default_factory=list)
    # (source wf_id, target type) pairs that already triggered their target —
    # so a completion is not counted twice after a restart.
    dep_triggered: list[list[str]] = field(default_factory=list)
    # Requests held until their dependency unlocks.
    dep_pending: list[QueuedRequestRecord] = field(default_factory=list)

    # Lifetime spending
    spent: dict[str, float] = field(default_factory=dict)

    # Observability counters (cumulative at checkpoint time)
    instances_run: int = 0
    completed: int = 0
    cancelled: int = 0
    failed: int = 0
    stale_cancels: int = 0
    walltime_cancels: int = 0
    budget_cancels: int = 0
    unfit_dropped: int = 0
    controller_errors: int = 0
    policy_cancels: int = 0
    policy_cycles: int = 0

    # What was learned about each workflow type: mean spending and peak
    # resource use of successful workflows ({type: {dim: {"n", "mean"}}}), and
    # per-type outcome totals (obs["budget"]["by_type"]).
    type_cost_stats: dict[str, dict] = field(default_factory=dict)
    type_resource_stats: dict[str, dict] = field(default_factory=dict)
    type_totals: dict[str, dict] = field(default_factory=dict)
    # Amounts raised after cancels at a workflow's own limit:
    # {"spending": {type: {dim: amount}}, "resources": {type: {key: amount}}}.
    type_raised: dict[str, dict] = field(default_factory=dict)
    # The allocation history (AllocationRecord as dicts) and credit for
    # workflows not finished yet: {wf_id: amount}.
    allocations: list[dict] = field(default_factory=list)
    pending_credit: dict[str, float] = field(default_factory=dict)

    # The campaign's goals as they are now (including changes the
    # controller made while it ran), and the scheduling policy's and the
    # controller's own state (state() / restore(); JSON-serializable).
    goals: list[dict] | None = None
    # [min, max] per metric over successful workflows, for goals (None: none).
    metric_range: dict[str, list[float]] | None = None
    # The same per workflow type, for a goal that names the types it counts.
    metric_range_by_type: dict[str, dict[str, list[float]]] | None = None
    # How many successful workflows have met each n-of-N goal so far.
    goal_hits: dict[str, int] | None = None
    policy_state: Any = None
    controller_state: Any = None
    # Written by a campaign that ended on its own (FINISHED_EXIT_REASONS).
    # Last, so existing positional construction keeps working.
    finished: bool = False
    exit_reason: str | None = None
    # Workflow types the controller added while the campaign ran.  Their code is
    # not saved: after a restart the controller has to add them again.
    added_workflows: list[str] = field(default_factory=list)
    # Model usage reported so far (CampaignOutcome.model_usage).
    model_usage: dict[str, float] = field(default_factory=dict)


# ── Serialization ─────────────────────────────────────────────────────────────


def _to_json(ckpt: CampaignCheckpoint) -> dict[str, Any]:
    d = asdict(ckpt)
    return d


def _request(r: dict) -> QueuedRequestRecord:
    """A request record; older checkpoints may carry ranges ("bounds"), now unused."""
    r = {k: v for k, v in r.items() if k != "bounds"}
    return QueuedRequestRecord(**known_fields(QueuedRequestRecord, r, "queued request"))


def _from_json(d: dict[str, Any]) -> CampaignCheckpoint:
    queue = [_request(r) for r in d.get("queue", [])]
    active = []
    for r in d.get("active", []):
        r = dict(r)
        # A checkpoint may carry declared_spending, which nothing reads.
        r.pop("declared_spending", None)
        if isinstance(r.get("request"), dict):
            r["request"] = _request(r["request"])
        active.append(
            ActiveWorkflowRecord(**known_fields(ActiveWorkflowRecord, r, "active workflow"))
        )
    return CampaignCheckpoint(
        campaign_name=d["campaign_name"],
        written_at=d.get("written_at", 0.0),
        version=d.get("version", CHECKPOINT_VERSION),
        finished=bool(d.get("finished", False)),
        exit_reason=d.get("exit_reason"),
        queue=queue,
        active=active,
        paused_wf_ids=d.get("paused_wf_ids", []),
        dep_satisfied=d.get("dep_satisfied", []),
        dep_triggered=d.get("dep_triggered", []),
        dep_pending=[_request(r) for r in d.get("dep_pending", [])],
        added_workflows=d.get("added_workflows", []),
        model_usage=d.get("model_usage", {}),
        spent=d.get("spent", {}),
        instances_run=d.get("instances_run", 0),
        completed=d.get("completed", 0),
        cancelled=d.get("cancelled", 0),
        failed=d.get("failed", 0),
        stale_cancels=d.get("stale_cancels", 0),
        walltime_cancels=d.get("walltime_cancels", 0),
        budget_cancels=d.get("budget_cancels", 0),
        unfit_dropped=d.get("unfit_dropped", 0),
        controller_errors=d.get("controller_errors", 0),
        policy_cancels=d.get("policy_cancels", 0),
        policy_cycles=d.get("policy_cycles", 0),
        type_cost_stats=d.get("type_cost_stats", {}),
        type_resource_stats=d.get("type_resource_stats", {}),
        type_totals=d.get("type_totals", {}),
        type_raised=d.get("type_raised", {}),
        allocations=d.get("allocations", []),
        pending_credit=d.get("pending_credit", {}),
        goals=d.get("goals"),
        metric_range=d.get("metric_range"),
        metric_range_by_type=d.get("metric_range_by_type"),
        goal_hits=d.get("goal_hits"),
        policy_state=d.get("policy_state"),
        controller_state=d.get("controller_state"),
    )


# ── I/O ───────────────────────────────────────────────────────────────────────


def checkpoint_path(checkpoint_dir: str, campaign_name: str) -> Path:
    return Path(checkpoint_dir) / f"{campaign_name}.json"


def serialize_checkpoint(ckpt: CampaignCheckpoint) -> str:
    """The checkpoint as JSON text.

    Call it where the state lives (the event loop) and hand only the text to
    another thread: serializing there would walk dicts the loop keeps
    changing.
    """
    # The two lists that grow with every finished workflow are added as text:
    # walking them record by record each time made a long campaign slow.
    lines = getattr(ckpt.allocations, "lines", None)
    if lines is None:
        lines = [json.dumps(r, default=_json_default) for r in ckpt.allocations]
    grown = {
        "dep_triggered": json.dumps(ckpt.dep_triggered, default=_json_default),
        "allocations": "[\n    " + ",\n    ".join(lines) + "\n  ]",
    }
    bare = replace(ckpt, **{name: [] for name in grown})
    text = json.dumps(_to_json(bare), indent=2, default=_json_default)
    for name, rows in grown.items():
        # Two spaces deep is a field of the checkpoint itself, and a string
        # cannot hold a line break, so this is found once.
        text = text.replace(f'\n  "{name}": []', f'\n  "{name}": {rows}', 1)
    return text


def archive_checkpoint(path: Path | str, label: str) -> Path | None:
    """Move a checkpoint aside as ``<name>.<label>-<time>.json``; None if it failed."""
    path = Path(path)
    target = path.with_name(f"{path.stem}.{label}-{time.strftime('%Y%m%dT%H%M%S')}{path.suffix}")
    try:
        os.replace(path, target)
    except OSError:
        logger.warning(f"[CKPT] could not move {path} aside", exc_info=True)
        return None
    return target


def write_checkpoint(path: Path | str, ckpt: CampaignCheckpoint | str) -> None:
    """Atomically write a checkpoint (or its serialize_checkpoint() text) to disk.

    Silently logs errors; never raises.  Each call creates a unique .tmp file
    so concurrent writes from the policy-cycle thread pool and the shutdown
    path don't race on the same temp file.
    """
    import tempfile  # noqa: PLC0415

    path = Path(path)
    tmp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_str = tempfile.mkstemp(dir=path.parent, prefix=path.stem + ".", suffix=".tmp")
        tmp = Path(tmp_str)
        text = ckpt if isinstance(ckpt, str) else serialize_checkpoint(ckpt)
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
        logger.debug(f"[CKPT] wrote {path}")
    except Exception:
        logger.warning(f"[CKPT] write failed: {path}", exc_info=True)
        if tmp is not None:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)


def read_checkpoint(path: Path | str) -> CampaignCheckpoint | None:
    """Read checkpoint from disk.  Returns None if file missing or corrupt."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with path.open() as fh:
            d = json.load(fh)
        ckpt = _from_json(d)
        logger.info(
            f"[CKPT] loaded {path} "
            f"(cycles={ckpt.policy_cycles} "
            f"queued={len(ckpt.queue)} "
            f"active={len(ckpt.active)})"
        )
        return ckpt
    except Exception:
        logger.warning(f"[CKPT] read failed (corrupt?): {path}", exc_info=True)
        return None
