"""Authoritative coordinator state for every protected dependency.

The coordinator is the *only* component allowed to transition circuit
state.  Three mechanisms make the shared state safe under hot config
updates and network partitions:

* A monotonically increasing ``fencing`` token on every state transition
  and every config epoch.  Replicas embed the token they observed in each
  outcome report; stale tokens are rejected, so a late success can never
  overwrite a newer failure counter.
* Append-only bounded sliding windows instead of mutable
  success/failure counters, so concurrent reports cannot clobber one
  another.
* A single coordinator-owned probe token per half-open round, bounding
  the number of probes and preventing post-partition probe bursts.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .bounds import Bounds


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class ReportStatus(str, Enum):
    ACCEPTED = "ACCEPTED"
    STALE_FENCING = "STALE_FENCING"
    UNKNOWN_PROBE = "UNKNOWN_PROBE"


@dataclass(frozen=True)
class Thresholds:
    """Trip rule evaluated on the rolling window."""

    min_volume: int
    failure_rate: float

    def should_trip(self, samples: int, failures: int) -> bool:
        if samples < self.min_volume or samples == 0:
            return False
        return failures / samples >= self.failure_rate


@dataclass(frozen=True)
class Snapshot:
    dependency: str
    state: CircuitState
    fencing: int
    epoch: int
    probe_token: Optional[int]
    probes_remaining: int
    threshold: Thresholds


@dataclass
class _Window:
    """Append-only fixed-cap rolling window of (timestamp, success)."""

    horizon: float
    cap: int
    samples: deque = field(default_factory=deque)

    def evict(self, now: float) -> None:
        cutoff = now - self.horizon
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()

    def add(self, timestamp: float, success: bool, now: float) -> None:
        self.evict(now)
        if timestamp < now - self.horizon:
            return
        self.samples.append((timestamp, success))
        while len(self.samples) > self.cap:
            self.samples.popleft()

    def stats(self, now: float) -> tuple[int, int]:
        self.evict(now)
        failures = sum(1 for _ts, ok in self.samples if not ok)
        return len(self.samples), failures


@dataclass
class _Record:
    dependency: str
    threshold: Thresholds
    epoch: int
    window: _Window
    state: CircuitState = CircuitState.CLOSED
    fencing: int = 1
    opened_at: float = 0.0
    half_open_at: float = 0.0
    probe_token: Optional[int] = None
    probes_remaining: int = 0
    probes_issued: int = 0
    dedupe: set = field(default_factory=set)
    dedupe_order: deque = field(default_factory=deque)
    seen_replicas: set = field(default_factory=set)


class CoordinatorStore:
    def __init__(
        self,
        clock,
        bounds: Optional[Bounds] = None,
        window_horizon: float = 10.0,
    ) -> None:
        self.clock = clock
        self.bounds = bounds or Bounds()
        self.window_horizon = window_horizon
        self._records: dict[str, _Record] = {}
        self.probes_issued = 0

    def register(
        self, dependency: str, threshold: Thresholds
    ) -> Snapshot:
        if dependency not in self._records:
            self._records[dependency] = _Record(
                dependency=dependency,
                threshold=threshold,
                epoch=1,
                window=_Window(
                    horizon=self.window_horizon,
                    cap=self.bounds.sliding_window_cap,
                ),
            )
        return self._snapshot_of(self._require(dependency))

    def dependencies(self) -> tuple[str, ...]:
        return tuple(sorted(self._records))

    def snapshot(self, replica_id: Optional[str], payload: dict) -> dict:
        record = self._require(payload["dependency"])
        if replica_id is not None:
            record.seen_replicas.add(replica_id)
        return {"snapshot": Snapshot(
            dependency=record.dependency,
            state=record.state,
            fencing=record.fencing,
            epoch=record.epoch,
            probe_token=record.probe_token,
            probes_remaining=record.probes_remaining,
            threshold=record.threshold,
        )}

    def update_config(
        self, dependency: str, threshold: Thresholds
    ) -> Snapshot:
        """Hot threshold update.

        Bumps the config epoch and fencing so every replica must refresh
        before its next outcome is accepted.  Existing window samples stay
        valid; only the evaluation rule changes, which keeps the decision
        deterministic for all replicas.
        """
        record = self._require(dependency)
        record.threshold = threshold
        record.epoch += 1
        record.fencing += 1
        now = self.clock.now()
        if record.state is CircuitState.CLOSED:
            self._reevaluate(record, now)
        return self._snapshot_of(self._require(dependency))

    def try_probe(self, replica_id: str, payload: dict) -> dict:
        record = self._require(payload["dependency"])
        now = self.clock.now()
        record.seen_replicas.add(replica_id)
        self._drive_timers(record, now)

        granted = False
        if record.state is CircuitState.HALF_OPEN and record.probes_remaining > 0:
            record.probes_remaining -= 1
            self.probes_issued += 1
            record.probes_issued += 1
            granted = True
        return {
            "granted": granted,
            "probe_token": record.probe_token,
            "snapshot": self._snapshot_of(record),
        }

    def report(self, replica_id: str, payload: dict) -> dict:
        record = self._require(payload["dependency"])
        now = self.clock.now()
        record.seen_replicas.add(replica_id)
        self._drive_timers(record, now)

        request_id = payload["request_id"]
        if request_id in record.dedupe:
            # Idempotent replay after a transport retry.
            return {"status": ReportStatus.ACCEPTED.value,
                    "snapshot": self._snapshot_of(record)}

        if payload.get("probe"):
            if payload.get("probe_token") != record.probe_token:
                return {"status": ReportStatus.UNKNOWN_PROBE.value,
                        "snapshot": self._snapshot_of(record)}
            if payload["fencing"] != record.fencing:
                # Stale result from an old config epoch or a superseded
                # circuit generation. It must never mutate current state.
                return {"status": ReportStatus.STALE_FENCING.value,
                        "snapshot": self._snapshot_of(record)}
            self._remember(record, request_id)
            self._consume_probe(record, payload["success"], now)
        else:
            if payload["fencing"] != record.fencing:
                return {"status": ReportStatus.STALE_FENCING.value,
                        "snapshot": self._snapshot_of(record)}
            record.window.add(payload["timestamp"], payload["success"], now)
            self._remember(record, request_id)
            if record.state is CircuitState.CLOSED:
                self._reevaluate(record, now)

        return {"status": ReportStatus.ACCEPTED.value,
                "snapshot": self._snapshot_of(record)}

    def report_batch(self, replica_id: str, payload: dict) -> dict:
        """Apply a bounded batch of outcome reports in one message.

        Each item is processed independently so one stale result never
        discards the rest; the newest snapshot is returned for cache
        refresh.
        """
        statuses = []
        latest: Optional[Snapshot] = None
        for item in payload["items"]:
            response = self.report(replica_id, item)
            statuses.append(response["status"])
            latest = response["snapshot"]
        return {"statuses": statuses,
                "snapshot": latest if latest is not None
                else self._snapshot_of(self._require(payload["dependency"]))}

    def tick(self, now: Optional[float] = None) -> None:
        current = self.clock.now() if now is None else now
        for record in self._records.values():
            self._drive_timers(record, current)

    def window_stats(self, dependency: str) -> tuple[int, int]:
        record = self._require(dependency)
        return record.window.stats(self.clock.now())

    def current_snapshot(self, dependency: str) -> Snapshot:
        return self._snapshot_of(self._require(dependency))

    def _snapshot_of(self, record: _Record) -> Snapshot:
        return Snapshot(
            dependency=record.dependency,
            state=record.state,
            fencing=record.fencing,
            epoch=record.epoch,
            probe_token=record.probe_token,
            probes_remaining=record.probes_remaining,
            threshold=record.threshold,
        )

    def replicas_seen(self, dependency: str) -> frozenset[str]:
        return frozenset(self._require(dependency).seen_replicas)

    def memory_footprint(self) -> dict:
        """Bounded per-dependency memory accounting."""
        result = {}
        for name, record in self._records.items():
            result[name] = {
                "window": len(record.window.samples),
                "window_cap": self.bounds.sliding_window_cap,
                "dedupe": len(record.dedupe),
                "dedupe_cap": self.bounds.dedupe_cap,
            }
        return result

    def _consume_probe(
        self, record: _Record, success: bool, now: float
    ) -> None:
        if success:
            record.window.add(now, True, now)
            self._transition(record, CircuitState.CLOSED, now)
            return
        record.window.add(now, False, now)
        if record.probes_remaining == 0:
            # Probe round exhausted with at least one failure: reopen.
            self._transition(record, CircuitState.OPEN, now)
        # Otherwise wait for the remaining probes; the probe timeout closes
        # the round if results never arrive.

    def _drive_timers(self, record: _Record, now: float) -> None:
        if record.state is CircuitState.OPEN:
            if now - record.opened_at >= self.bounds.open_cooldown:
                self._transition(record, CircuitState.HALF_OPEN, now)
        elif record.state is CircuitState.HALF_OPEN:
            round_elapsed = now - record.half_open_at
            if (
                record.probes_remaining > 0
                and round_elapsed < self.bounds.probe_timeout
            ):
                # Round still open: keep waiting for probes or results.
                return
            if round_elapsed >= self.bounds.probe_timeout:
                # Probe round timed out without a decisive answer.
                self._transition(record, CircuitState.OPEN, now)

    def _reevaluate(self, record: _Record, now: float) -> None:
        samples, failures = record.window.stats(now)
        if record.threshold.should_trip(samples, failures):
            self._transition(record, CircuitState.OPEN, now)

    def _transition(
        self, record: _Record, new_state: CircuitState, now: float
    ) -> None:
        record.fencing += 1
        record.state = new_state
        if new_state is CircuitState.OPEN:
            record.opened_at = now
            record.half_open_at = 0.0
            record.probe_token = None
            record.probes_remaining = 0
            record.probes_issued = 0
        elif new_state is CircuitState.HALF_OPEN:
            record.half_open_at = now
            record.probe_token = record.fencing
            record.probes_remaining = self.bounds.max_probe_round
            record.probes_issued = 0
        else:  # CLOSED
            record.half_open_at = 0.0
            record.probe_token = None
            record.probes_remaining = 0
            record.probes_issued = 0
            # Fresh start after a successful probe round: keeping the old
            # failure samples would immediately re-trip a healthy upstream.
            record.window.samples.clear()

    def _remember(self, record: _Record, request_id: str) -> None:
        if request_id in record.dedupe:
            return
        record.dedupe.add(request_id)
        record.dedupe_order.append(request_id)
        if len(record.dedupe) > self.bounds.dedupe_cap:
            oldest = record.dedupe_order.popleft()
            record.dedupe.discard(oldest)

    def _require(self, dependency: str) -> _Record:
        try:
            return self._records[dependency]
        except KeyError as exc:
            raise KeyError(
                f"dependency {dependency!r} is not registered"
            ) from exc
