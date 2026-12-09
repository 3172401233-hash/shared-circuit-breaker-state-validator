"""Simulated transport between gateway replicas and the coordinator.

The transport is synchronous on the virtual clock: a call either resolves
immediately at the current timestamp or raises :class:`TransportError` while
the caller is partitioned.  Every delivered message is counted so the
validator can assert fixed traffic bounds.
"""

from __future__ import annotations

from typing import Any


class TransportError(Exception):
    """Raised when a message cannot reach the coordinator."""


class SimTransport:
    def __init__(self, coordinator=None) -> None:
        self.coordinator = coordinator
        self._partitioned: set[str] = set()
        self.messages_delivered = 0
        self.bytes_delivered = 0

    def partition(self, replica_id: str) -> None:
        self._partitioned.add(replica_id)

    def heal(self, replica_id: str) -> None:
        self._partitioned.discard(replica_id)

    def is_partitioned(self, replica_id: str) -> bool:
        return replica_id in self._partitioned

    def call(
        self, replica_id: str, handler: Any, method: str, payload: dict
    ) -> dict:
        if replica_id in self._partitioned:
            raise TransportError(f"{replica_id} is partitioned from coordinator")
        fn = getattr(handler if handler is not None else self.coordinator, method)
        self.messages_delivered += 1
        self.bytes_delivered += _message_size(method, payload)
        return fn(replica_id, payload)

    def traffic_summary(self) -> dict:
        return {
            "messages": self.messages_delivered,
            "bytes": self.bytes_delivered,
        }


def _message_size(method: str, payload: dict) -> int:
    # Deterministic size model: fixed envelope plus one byte per key and
    # eight bytes for every integer/float payload value.
    size = 16 + len(method)
    for key, value in payload.items():
        size += len(key) + 1
        if isinstance(value, (int, float, bool)):
            size += 8
        elif isinstance(value, str):
            size += len(value)
        elif isinstance(value, (list, tuple)):
            size += 8 * len(value)
        elif isinstance(value, dict):
            size += 8 * len(value)
    return size
