"""Shared circuit breaker state with a single authoritative coordinator.

The package implements the protocol described in ``docs/DESIGN.md``:

* :mod:`circuit_breaker.store` holds the single source of truth per
  dependency and performs every state transition behind a fencing token.
* :mod:`circuit_breaker.replica` is the gateway side: an O(1) local cache on
  the normal request path, bounded buffered outcome reporting, and
  fail-closed behaviour while partitioned.
* :mod:`circuit_breaker.harness` wires replicas, the coordinator and a
  simulated partitionable transport onto one virtual clock.
"""

from .bounds import Bounds
from .store import CircuitState, CoordinatorStore, Snapshot
from .replica import Decision, GatewayReplica, Outcome
from .harness import Cluster, SimTransport, TransportError

__all__ = [
    "Bounds",
    "CircuitState",
    "CoordinatorStore",
    "Snapshot",
    "Decision",
    "GatewayReplica",
    "Outcome",
    "Cluster",
    "SimTransport",
    "TransportError",
]
