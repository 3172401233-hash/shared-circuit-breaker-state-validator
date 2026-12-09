"""Test harness wiring replicas and the coordinator onto one clock."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from .bounds import Bounds
from .clock import VirtualClock
from .replica import Decision, GatewayReplica, Outcome
from .store import CircuitState, CoordinatorStore, Snapshot, Thresholds
from .transport import SimTransport, TransportError


@dataclass
class RequestLog:
    time: float
    replica: str
    dependency: str
    decision: Decision
    actually_healthy: bool
    probe: bool

    @property
    def wrong_reject(self) -> bool:
        return self.decision is Decision.REJECT and self.actually_healthy

    @property
    def wrong_allow(self) -> bool:
        return self.decision is Decision.ALLOW and not self.actually_healthy


class TrafficGenerator:
    """Drives replicas with a pluggable upstream health function."""

    def __init__(self, cluster: "Cluster") -> None:
        self.cluster = cluster
        self.logs: list[RequestLog] = []

    def request(
        self,
        replica: GatewayReplica,
        dependency: str,
        healthy: bool,
    ) -> RequestLog:
        decision, context = replica.handle_request(dependency)
        log = RequestLog(
            time=self.cluster.clock.now(),
            replica=replica.replica_id,
            dependency=dependency,
            decision=decision,
            actually_healthy=healthy,
            probe=context["probe"],
        )
        self.logs.append(log)
        if decision is Decision.ALLOW:
            outcome = (
                Outcome.SUCCESS if healthy else Outcome.FAILURE
            )
            replica.record_outcome(context, outcome)
        return log

    def wrong_decisions(
        self, after: float = 0.0
    ) -> tuple[list[RequestLog], list[RequestLog]]:
        rejects = [
            log for log in self.logs
            if log.time >= after and log.wrong_reject
        ]
        allows = [
            log for log in self.logs
            if log.time >= after and log.wrong_allow
        ]
        return rejects, allows


class ConvergenceOracle:
    """Ground truth and convergence bookkeeping."""

    def __init__(self, cluster: "Cluster") -> None:
        self.cluster = cluster
        self.heal_times: dict[str, float] = {}

    def mark_healed(self, dependency: str = "*") -> None:
        self.heal_times[dependency] = self.cluster.clock.now()

    def unique_state(self, dependency: str) -> Optional[CircuitState]:
        states = {
            replica.cached_snapshot(dependency).state
            for replica in self.cluster.replicas
            if replica.cached_snapshot(dependency) is not None
        }
        states.add(self.cluster.coordinator.current_snapshot(dependency).state)
        return next(iter(states)) if len(states) == 1 else None

    def unique_epoch(self, dependency: str) -> Optional[int]:
        epochs = {
            replica.cached_snapshot(dependency).epoch
            for replica in self.cluster.replicas
            if replica.cached_snapshot(dependency) is not None
        }
        epochs.add(self.cluster.coordinator.current_snapshot(dependency).epoch)
        return next(iter(epochs)) if len(epochs) == 1 else None

    def converged(self, dependency: str) -> bool:
        return self.unique_state(dependency) is not None

    def time_to_converge(self, dependency: str) -> Optional[float]:
        heal = self.heal_times.get(dependency, self.heal_times.get("*"))
        if heal is None or not self.converged(dependency):
            return None
        return self.cluster.clock.now() - heal


class Cluster:
    def __init__(
        self,
        replica_ids: tuple[str, ...] = ("gw-1", "gw-2", "gw-3"),
        bounds: Optional[Bounds] = None,
        window_horizon: float = 10.0,
    ) -> None:
        self.bounds = bounds or Bounds()
        self.clock = VirtualClock()
        self.coordinator = CoordinatorStore(
            self.clock, self.bounds, window_horizon
        )
        self.transport = SimTransport(self.coordinator)
        self.replicas = [
            GatewayReplica(rid, self.transport, self.clock, self.bounds)
            for rid in replica_ids
        ]
        self.generator = TrafficGenerator(self)
        self.oracle = ConvergenceOracle(self)
        self._cancels: list[Callable[[], None]] = []

    def add_dependency(
        self, name: str, threshold: Thresholds
    ) -> Snapshot:
        snapshot = self.coordinator.register(name, threshold)
        for replica in self.replicas:
            replica.bootstrap(name)
        for replica in self.replicas:
            cancel = self.clock.periodic(
                self.bounds.sync_interval,
                lambda r=replica, dep=name: r.periodic_sync(dep),
            )
            self._cancels.append(cancel)
        coordinator_cancel = self.clock.periodic(
            self.bounds.sync_interval, lambda: self.coordinator.tick()
        )
        self._cancels.append(coordinator_cancel)
        return snapshot

    def advance(self, seconds: float) -> None:
        self.clock.advance(seconds)

    def partition(self, replica_id: str) -> None:
        self.transport.partition(replica_id)

    def heal(self, replica_id: str) -> None:
        self.transport.heal(replica_id)

    def update_threshold(
        self, dependency: str, threshold: Thresholds
    ) -> Snapshot:
        return self.coordinator.update_config(dependency, threshold)

    def request(
        self,
        replica_id: str,
        dependency: str,
        healthy: bool,
    ) -> RequestLog:
        replica = self.by_id(replica_id)
        return self.generator.request(replica, dependency, healthy)

    def by_id(self, replica_id: str) -> GatewayReplica:
        for replica in self.replicas:
            if replica.replica_id == replica_id:
                return replica
        raise KeyError(replica_id)

    def stop(self) -> None:
        for cancel in self._cancels:
            cancel()
        self._cancels.clear()

    def traffic_summary(self) -> dict:
        summary = self.transport.traffic_summary()
        summary["control_messages"] = sum(
            replica.control_messages for replica in self.replicas
        )
        return summary
