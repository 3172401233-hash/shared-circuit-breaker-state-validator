"""Gateway replica: local fast path plus bounded coordinator sync.

Normal traffic never performs a synchronous coordinator call: the latest
authoritative snapshot is cached locally and every decision is O(1).
Outcomes are appended to a bounded buffer and flushed periodically.  While
partitioned the replica fails closed for open/half-open dependencies and
keeps at most ``outcome_buffer_cap`` reports for replay after the heal.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import count
from typing import Optional

from .bounds import Bounds
from .store import CircuitState, ReportStatus, Snapshot
from .transport import TransportError


class Decision(str, Enum):
    ALLOW = "ALLOW"
    REJECT = "REJECT"


class Outcome(str, Enum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"


@dataclass
class _CacheEntry:
    snapshot: Snapshot
    fetched_at: float

    def fresh(self, now: float, ttl: float) -> bool:
        return now - self.fetched_at <= ttl


class GatewayReplica:
    def __init__(
        self,
        replica_id: str,
        transport,
        clock,
        bounds: Optional[Bounds] = None,
    ) -> None:
        self.replica_id = replica_id
        self.transport = transport
        self.clock = clock
        self.bounds = bounds or Bounds()
        self._cache: dict[str, _CacheEntry] = {}
        self._buffers: dict[str, list[dict]] = {}
        self._sequence = count(1)
        self.control_messages = 0
        self.buffer_drops = 0
        self.stale_reports = 0
        self.rejected_while_partitioned = 0
        self.probes_attempted = 0

    def bootstrap(self, dependency: str) -> Snapshot:
        return self._refresh(dependency)

    def handle_request(self, dependency: str) -> tuple[Decision, dict]:
        """Admission decision and the request context to record later."""
        now = self.clock.now()
        entry = self._cache.get(dependency)
        if entry is None or not entry.fresh(now, self.bounds.cache_ttl):
            entry = self._safe_refresh(dependency, entry)

        context = {
            "dependency": dependency,
            "request_id": f"{self.replica_id}:{next(self._sequence)}",
            "timestamp": now,
            "fencing": None,
            "probe": False,
            "probe_token": None,
        }

        if entry is None:
            # No authoritative view available: fail closed.
            self.rejected_while_partitioned += 1
            return Decision.REJECT, context

        snapshot = entry.snapshot
        context["fencing"] = snapshot.fencing
        # While partitioned we cannot refresh authority: fail closed rather
        # than serve on a potentially stale CLOSED snapshot.  OPEN/HALF_OPEN
        # cached decisions below are already reject decisions.
        if self.transport.is_partitioned(self.replica_id):
            self.rejected_while_partitioned += 1
            return Decision.REJECT, context
        if snapshot.state is CircuitState.CLOSED:
            return Decision.ALLOW, context
        if snapshot.state is CircuitState.OPEN:
            if self.transport.is_partitioned(self.replica_id):
                self.rejected_while_partitioned += 1
            return Decision.REJECT, context

        # HALF_OPEN: every probe requires a coordinator-issued token, so
        # replicas can never burst probes after a partition heals.
        if self.transport.is_partitioned(self.replica_id):
            self.rejected_while_partitioned += 1
            return Decision.REJECT, context
        response = self.transport.call(
            self.replica_id,
            self._store_proxy(),
            "try_probe",
            {"dependency": dependency},
        )
        self.control_messages += 1
        if not response["granted"]:
            self._adopt(response["snapshot"])
            return Decision.REJECT, context
        self.probes_attempted += 1
        self._adopt(response["snapshot"])
        context["probe"] = True
        context["probe_token"] = response["probe_token"]
        context["fencing"] = response["snapshot"].fencing
        return Decision.ALLOW, context

    def record_outcome(self, context: dict, outcome: Outcome) -> None:
        item = {
            "dependency": context["dependency"],
            "request_id": context["request_id"],
            "timestamp": context["timestamp"],
            "fencing": context["fencing"],
            "success": outcome is Outcome.SUCCESS,
            "probe": context["probe"],
            "probe_token": context["probe_token"],
        }
        buffer = self._buffers.setdefault(item["dependency"], [])
        if len(buffer) >= self.bounds.outcome_buffer_cap:
            # Bounded memory: oldest unflushed report is discarded.
            buffer.pop(0)
            self.buffer_drops += 1
        buffer.append(item)

    def flush(self, dependency: str) -> None:
        buffer = self._buffers.get(dependency)
        if not buffer:
            return
        items = buffer[:]
        try:
            response = self.transport.call(
                self.replica_id,
                self._store_proxy(),
                "report_batch",
                {"dependency": dependency, "items": items},
            )
        except TransportError:
            return
        self.control_messages += 1
        buffer.clear()
        for status in response["statuses"]:
            if status == ReportStatus.STALE_FENCING.value:
                self.stale_reports += 1
        if response["snapshot"] is not None:
            self._adopt(response["snapshot"])

    def periodic_sync(self, dependency: str) -> None:
        self.flush(dependency)
        if self.transport.is_partitioned(self.replica_id):
            return
        self._safe_refresh(dependency, self._cache.get(dependency))

    def cached_snapshot(self, dependency: str) -> Optional[Snapshot]:
        entry = self._cache.get(dependency)
        return entry.snapshot if entry is not None else None

    def buffered_count(self, dependency: str) -> int:
        return len(self._buffers.get(dependency, ()))

    def memory_footprint(self) -> dict:
        return {
            "cache_entries": len(self._cache),
            "buffered": {
                dep: len(items) for dep, items in self._buffers.items()
            },
            "buffer_cap": self.bounds.outcome_buffer_cap,
        }

    def _refresh(self, dependency: str) -> Snapshot:
        response = self.transport.call(
            self.replica_id,
            self._store_proxy(),
            "snapshot",
            {"dependency": dependency},
        )
        self.control_messages += 1
        snapshot = self._adopt(response["snapshot"])
        return snapshot

    def _safe_refresh(
        self, dependency: str, previous: Optional[_CacheEntry]
    ) -> Optional[_CacheEntry]:
        try:
            snapshot = self._refresh(dependency)
        except TransportError:
            return previous
        return _CacheEntry(snapshot, self.clock.now())

    def _adopt(self, snapshot: Snapshot) -> Snapshot:
        self._cache[snapshot.dependency] = _CacheEntry(
            snapshot, self.clock.now()
        )
        return snapshot

    def _store_proxy(self):
        return self.transport.coordinator
