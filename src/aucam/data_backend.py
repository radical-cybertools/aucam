"""DataBackend: read/write side of the CM ↔ workflow telemetry channel."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from .reporter import LocalDictReporter, WorkflowReport, WorkflowReporter
from .types import CampaignDecision

logger = logging.getLogger(__name__)


def _json_default(value: Any) -> Any:
    """JSON for NumPy-style scalars and arrays (``.item()`` / ``.tolist()``)."""
    for method in ("tolist", "item"):
        fn = getattr(value, method, None)
        if callable(fn):
            return fn()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _encode_report(payload: dict) -> bytes:
    """A report as UTF-8 JSON, the one format reports are stored in.

    Raise TypeError if the score or metrics cannot be written as JSON.
    """
    try:
        return json.dumps(payload, default=_json_default).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"report is not JSON-serializable ({exc}); with a Redis DataBackend, "
            "score and metrics must be numbers, strings, booleans, None, lists or "
            "dicts of these (NumPy scalars and arrays are converted)"
        ) from exc


def _decode_report(raw: bytes | None, key: str = "?") -> dict | None:
    """Decode a report stored in Redis: a UTF-8 JSON object, else None.

    Every writer (``aucam_client`` and the Python reporter) writes JSON.
    Anything else is ignored with a warning, never unpickled: unpickling runs
    code chosen by whoever wrote the value.
    """
    if not raw:
        return None
    if raw[:1] == b"\x80":  # pickle protocol header
        logger.warning(
            "[DATA] report %r is pickled; pickled reports are not read (only JSON) — ignored",
            key,
        )
        return None
    try:
        data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
    except (UnicodeDecodeError, ValueError):
        logger.warning("[DATA] report %r is not valid UTF-8 JSON — ignored", key)
        return None
    if not isinstance(data, dict):
        logger.warning("[DATA] report %r is not a JSON object — ignored", key)
        return None
    return data


@runtime_checkable
class DataBackend(Protocol):
    """Protocol satisfied by all concrete data-backend implementations."""

    # ── CM → workflow signal channel ──────────────────────────────────────────

    async def write_signal(self, wf_id: str, decision: CampaignDecision) -> None:
        """Deliver a CM decision (PAUSE / RESUME / CANCEL) to the workflow."""
        ...

    async def poll_signal(self, wf_id: str) -> CampaignDecision | None:
        """Peek at the pending signal for wf_id without consuming it."""
        ...

    async def clear_signal(self, wf_id: str) -> None:
        """Remove the pending signal (called by the reporter after consumption)."""
        ...

    # ── Workflow → CM report channel ──────────────────────────────────────────

    def make_reporter(self, wf_id: str) -> WorkflowReporter:
        """Create a reporter the workflow uses to push scores and poll signals."""
        ...

    async def get_report(self, wf_id: str) -> WorkflowReport | None:
        """Return the latest report for wf_id, or None if none yet."""
        ...

    async def delete_report(self, wf_id: str) -> None:
        """Remove the report entry when a workflow finishes or is cancelled."""
        ...

    # ── Connection descriptor ─────────────────────────────────────────────────

    def endpoint(self) -> str | None:
        """Return the connection string for programs that report (None = in-process)."""
        ...


class LocalDictBackend:
    """
    In-process backend backed by plain dicts.

    Safe for asyncio (single event-loop, no threads).  Used as the automatic
    fallback in tests and single-node runs where Dragon/Redis are unavailable.
    """

    def __init__(self) -> None:
        self._store: dict[str, WorkflowReport] = {}
        self._signals: dict[str, CampaignDecision] = {}

    def endpoint(self) -> None:
        return None

    # ── Signal channel ────────────────────────────────────────────────────────

    async def write_signal(self, wf_id: str, decision: CampaignDecision) -> None:
        self._signals[wf_id] = decision

    async def poll_signal(self, wf_id: str) -> CampaignDecision | None:
        return self._signals.get(wf_id)

    async def clear_signal(self, wf_id: str) -> None:
        self._signals.pop(wf_id, None)

    # ── Report channel ────────────────────────────────────────────────────────

    def make_reporter(self, wf_id: str) -> WorkflowReporter:
        return LocalDictReporter(wf_id=wf_id, store=self._store, signals=self._signals)

    def sync_get_report(self, wf_id: str) -> WorkflowReport | None:
        """Synchronous read for use in done-callbacks (in-process only)."""
        return self._store.get(wf_id)

    async def get_report(self, wf_id: str) -> WorkflowReport | None:
        return self._store.get(wf_id)

    async def delete_report(self, wf_id: str) -> None:
        # The signal goes with it, as on the HPC backends: delete_report
        # retires the workflow, and a signal left for one that has gone is
        # read by whatever is given its id next.
        self._store.pop(wf_id, None)
        self._signals.pop(wf_id, None)


# ---------------------------------------------------------------------------
# HPC data backends — CM ↔ workflow communication on HPC nodes.
# ---------------------------------------------------------------------------


class RadexDragonBackend:
    """
    CM ↔ workflow communication channel backed by radex DragonClient.

    Usage (head node):
        rdb = await DragonDataBackend(...)         # Rhapsody owns the DDict
        descriptor = rdb.endpoints[0].serialize()
        backend = RadexDragonBackend(descriptor)
        spec = CampaignSpec(..., data_backend=backend)

    Radex has no delete for picklable items; clear_signal and delete_report
    overwrite with None as a consumed sentinel.
    """

    def __init__(self, descriptor: str) -> None:

        self._descriptor = descriptor
        self._lock = threading.Lock()
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from radex.clients.core import DragonClient  # noqa: PLC0415

            self._client = DragonClient(self._descriptor, 5)
        return self._client

    def endpoint(self) -> str:
        return self._descriptor

    def close(self) -> None:
        """Release the persistent DragonClient before DDict teardown.

        Must be called before the backing DDict is destroyed (i.e. before
        DragonDataBackend.shutdown()), otherwise the C++ destructor tries to
        detach from an already-destroyed DDict and prints DRAGON_OBJECT_DESTROYED.
        """
        with self._lock:
            self._client = None

    # ── Signal channel (CM → workflow) ────────────────────────────────────────

    async def write_signal(self, wf_id: str, decision: CampaignDecision) -> None:
        import asyncio  # noqa: PLC0415

        lock, value = self._lock, decision.value

        def _write() -> None:
            with lock:
                self._get_client().put_picklable(f"{wf_id}:signal", value)

        await asyncio.to_thread(_write)

    async def poll_signal(self, wf_id: str) -> CampaignDecision | None:
        import asyncio  # noqa: PLC0415

        lock, key = self._lock, f"{wf_id}:signal"

        def _peek():
            with lock:
                client = self._get_client()
                if not client.contains(key):
                    return None
                return client.get_picklable(key)

        raw = await asyncio.to_thread(_peek)
        return CampaignDecision(raw) if raw else None

    async def clear_signal(self, wf_id: str) -> None:
        import asyncio  # noqa: PLC0415

        lock, key = self._lock, f"{wf_id}:signal"

        def _clear() -> None:
            with lock:
                client = self._get_client()
                if client.contains(key):
                    client.put_picklable(key, None)

        await asyncio.to_thread(_clear)

    # ── Report channel (workflow → CM) ────────────────────────────────────────

    def make_reporter(self, wf_id: str) -> RadexDragonReporter:
        return RadexDragonReporter(wf_id=wf_id, descriptor=self._descriptor)

    async def get_report(self, wf_id: str) -> WorkflowReport | None:
        import asyncio  # noqa: PLC0415

        lock = self._lock

        def _read():
            with lock:
                client = self._get_client()
                if not client.contains(wf_id):
                    return None
                return client.get_picklable(wf_id)

        raw = await asyncio.to_thread(_read)
        if not isinstance(raw, dict):
            return None
        return WorkflowReport.from_dict(raw, wf_id)

    async def delete_report(self, wf_id: str) -> None:
        import asyncio  # noqa: PLC0415

        lock, sig_key = self._lock, f"{wf_id}:signal"

        def _del() -> None:
            with lock:
                client = self._get_client()
                if client.contains(wf_id):
                    client.put_picklable(wf_id, None)
                if client.contains(sig_key):
                    client.put_picklable(sig_key, None)

        await asyncio.to_thread(_del)


class RadexDragonReporter(WorkflowReporter):
    """Reporter using radex DragonClient inside Dragon worker processes.

    Synchronous calls only — no asyncio.to_thread: Dragon worker processes
    are dedicated, and to_thread doesn't work in Dragon's function_task env.
    """

    def __init__(self, wf_id: str, descriptor: str) -> None:
        self._wf_id = wf_id
        self._descriptor = descriptor

    async def emit(
        self,
        *,
        score: Any = None,
        metrics: dict | None = None,
        iteration: int = 0,
    ) -> None:
        import time as _time  # noqa: PLC0415

        from radex.clients.core import DragonClient  # noqa: PLC0415

        payload = {
            "wf_id": self._wf_id,
            "score": score,
            "metrics": metrics or {},
            "emitted_at": _time.time(),
            "iteration": iteration,
        }
        DragonClient(self._descriptor, 5).put_picklable(self._wf_id, payload)

    async def poll(self) -> CampaignDecision | None:
        from radex.clients.core import DragonClient  # noqa: PLC0415

        key = f"{self._wf_id}:signal"
        client = DragonClient(self._descriptor, 1)
        if not client.contains(key):
            return None
        val = client.get_picklable(key)
        if val is None:
            return None
        client.put_picklable(key, None)
        return CampaignDecision(val)


def _parse_endpoint(descriptor: str) -> tuple[str, int]:
    """``host:port``, ``[ipv6]:port`` or ``ipv6:port`` -> (host, port)."""
    host, sep, port = descriptor.strip().rpartition(":")
    if not sep or not host or not port.isdigit():
        raise ValueError(f"Redis endpoint must be host:port, got {descriptor!r}")
    return host.strip("[]"), int(port)


# Longest one attempt to reach Redis may take (redis-py may try a few times).
REDIS_TIMEOUT_S = 30.0


class _RedisConnection:
    """One redis-py client per endpoint, made on first use (D1).

    redis-py clients are thread-safe and pool their connections, so every
    asyncio.to_thread() call shares one instead of opening a TCP connection
    per call.
    """

    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port
        self._client: Any = None
        self._lock = threading.Lock()

    def client(self) -> Any:
        with self._lock:
            if self._client is None:
                import redis  # noqa: PLC0415

                self._client = redis.Redis(
                    host=self.host,
                    port=self.port,
                    protocol=2,
                    # A server that keeps the connection open and does not
                    # answer must not block its thread for good.
                    socket_timeout=REDIS_TIMEOUT_S,
                    socket_connect_timeout=REDIS_TIMEOUT_S,
                )
            return self._client

    def close(self) -> None:
        with self._lock:
            client, self._client = self._client, None
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()


class RhapsodyRedisBackend:
    """
    DataBackend backed by a Redis instance managed by Rhapsody.

    Usage:
        descriptor = redis_data_backend.endpoints[0].serialize()  # "host:port"
        backend = RhapsodyRedisBackend(descriptor)
        spec = CampaignSpec(..., data_backend=backend)
    """

    def __init__(self, descriptor: str) -> None:
        self._host, self._port = _parse_endpoint(descriptor)
        self._conn = _RedisConnection(self._host, self._port)

    def endpoint(self) -> str:
        host = f"[{self._host}]" if ":" in self._host else self._host
        return f"{host}:{self._port}"

    def close(self) -> None:
        """Close the shared Redis connection (optional; also on garbage collection)."""
        self._conn.close()

    async def _call(self, fn: Callable[[Any], Any]) -> Any:
        return await asyncio.to_thread(lambda: fn(self._conn.client()))

    # ── Signal channel ────────────────────────────────────────────────────────

    async def write_signal(self, wf_id: str, decision: CampaignDecision) -> None:
        await self._call(lambda r: r.set(f"{wf_id}:signal", decision.value))

    async def poll_signal(self, wf_id: str) -> CampaignDecision | None:
        raw = await self._call(lambda r: r.get(f"{wf_id}:signal"))
        return CampaignDecision(raw.decode()) if raw else None

    async def clear_signal(self, wf_id: str) -> None:
        await self._call(lambda r: r.delete(f"{wf_id}:signal"))

    # ── Report channel ────────────────────────────────────────────────────────

    def make_reporter(self, wf_id: str) -> RhapsodyRedisReporter:
        return RhapsodyRedisReporter(wf_id=wf_id, host=self._host, port=self._port, conn=self._conn)

    async def get_report(self, wf_id: str) -> WorkflowReport | None:
        data = _decode_report(await self._call(lambda r: r.get(wf_id)), wf_id)
        if data is None:
            return None
        return WorkflowReport.from_dict(data, wf_id)

    async def delete_report(self, wf_id: str) -> None:
        await self._call(lambda r: r.delete(wf_id, f"{wf_id}:signal"))


class RhapsodyRedisReporter(WorkflowReporter):
    """Reporter that reads/writes Redis via redis-py (blocking, wrapped in to_thread)."""

    def __init__(
        self, wf_id: str, host: str, port: int, conn: _RedisConnection | None = None
    ) -> None:
        self._wf_id = wf_id
        self._host = host
        self._port = port
        self._conn = conn if conn is not None else _RedisConnection(host, port)

    async def emit(
        self,
        *,
        score: Any = None,
        metrics: dict | None = None,
        iteration: int = 0,
    ) -> None:
        payload = {
            "wf_id": self._wf_id,
            "score": score,
            "metrics": metrics or {},
            "emitted_at": time.time(),
            "iteration": iteration,
        }
        # The same JSON as aucam_client writes; encoded here so a value
        # that is not JSON fails in the workflow's own emit() call.
        data = _encode_report(payload)
        wf_id = self._wf_id
        await asyncio.to_thread(lambda: self._conn.client().set(wf_id, data))

    async def poll(self) -> CampaignDecision | None:
        key = f"{self._wf_id}:signal"

        def _pop() -> bytes | None:
            # GET and DEL in one transaction: a signal written in between is
            # not lost.
            pipe = self._conn.client().pipeline(transaction=True)
            pipe.get(key)
            pipe.delete(key)
            raw, _ = pipe.execute()
            return raw

        raw = await asyncio.to_thread(_pop)
        return CampaignDecision(raw.decode()) if raw else None
