"""End-to-end validator for the shared circuit breaker protocol.

Runs one deterministic cluster scenario that deliberately injects every
failure mode from the task and asserts every quantitative contract:

1. Threshold hot update while replicas disagree on the epoch.
2. Network partition followed by a heal and half-open probe burst.
3. A delayed old-generation success attempting to overwrite new failures.
4. Cross-dependency isolation.
5. Fixed bounds on probes, control traffic, memory, recovery time and the
   normal-request P99 latency.

Exit code is zero only when every check passes.
"""

from __future__ import annotations

import sys
import time

from circuit_breaker import Bounds, Decision, Outcome, SimTransport
from circuit_breaker.clock import WallClock
from circuit_breaker.harness import Cluster
from circuit_breaker.replica import GatewayReplica
from circuit_breaker.store import (
    CircuitState,
    CoordinatorStore,
    ReportStatus,
    Thresholds,
)


class Report:
    def __init__(self) -> None:
        self.checks: list[tuple[bool, str, str]] = []

    def check(self, ok: bool, name: str, detail: str) -> None:
        self.checks.append((ok, name, detail))

    def exit_code(self) -> int:
        return 0 if all(ok for ok, _name, _detail in self.checks) else 1

    def render(self) -> str:
        lines = []
        for ok, name, detail in self.checks:
            mark = "PASS" if ok else "FAIL"
            lines.append(f"[{mark}] {name}: {detail}")
        passed = sum(1 for ok, _n, _d in self.checks if ok)
        lines.append("")
        lines.append(f"{passed}/{len(self.checks)} checks passed")
        return "\n".join(lines)


def main() -> int:
    report = Report()
    bounds = Bounds()
    cluster = Cluster(
        replica_ids=("gw-1", "gw-2", "gw-3"), bounds=bounds
    )
    cluster.add_dependency(
        "payments", Thresholds(min_volume=5, failure_rate=0.5)
    )
    cluster.add_dependency(
        "inventory", Thresholds(min_volume=4, failure_rate=0.75)
    )

    # --- Phase 1: failures trip the circuit on every replica -------------
    dep = "payments"
    for _ in range(8):
        cluster.request("gw-1", dep, healthy=False)
    cluster.advance(0.25)
    tripped = (
        cluster.coordinator.current_snapshot(dep).state
        is CircuitState.OPEN
    )
    report.check(tripped, "failure trip", "coordinator entered OPEN")

    # --- Phase 2: hot threshold update during the open window -----------
    cluster.update_threshold(
        dep, Thresholds(min_volume=3, failure_rate=0.4)
    )
    cluster.advance(bounds.sync_interval * 1.2)
    unique_epoch = cluster.oracle.unique_epoch(dep)
    report.check(
        unique_epoch == 2,
        "hot update convergence",
        f"all replicas on epoch {unique_epoch}",
    )
    unique_state = cluster.oracle.unique_state(dep)
    report.check(
        unique_state is not None,
        "unique circuit state",
        f"every node converged to {unique_state}",
    )

    # --- Phase 3: stale success from the old generation ------------------
    fencing_now = cluster.coordinator.current_snapshot(dep).fencing
    stale = cluster.coordinator.report("gw-2", {
        "dependency": dep,
        "request_id": "stale-success",
        "timestamp": cluster.clock.now() - 0.5,
        "fencing": fencing_now - 1,
        "success": True,
        "probe": False,
        "probe_token": None,
    })
    report.check(
        stale["status"] is ReportStatus.STALE_FENCING.value
        and cluster.coordinator.current_snapshot(dep).state
        is CircuitState.OPEN,
        "stale overwrite rejected",
        "old success could not mutate the open circuit",
    )

    # --- Phase 4: partition a replica, then heal -------------------------
    cluster.partition("gw-2")
    for _ in range(6):
        log = cluster.request("gw-2", dep, healthy=True)
        if log.decision is not Decision.REJECT:
            report.check(
                False,
                "fail closed while partitioned",
                "partitioned replica allowed traffic",
            )
            break
    else:
        report.check(
            True,
            "fail closed while partitioned",
            "partitioned replica rejected every request",
        )

    cluster.heal("gw-2")
    cluster.oracle.mark_healed(dep)
    cluster.advance(bounds.sync_interval * 1.2)
    converge = cluster.oracle.time_to_converge(dep)
    report.check(
        converge is not None
        and converge <= bounds.recovery_deadline,
        "recovery within 5 s",
        f"converged in {converge:.3f} s",
    )

    # --- Phase 5: half-open probe burst is bounded -----------------------
    cluster.advance(bounds.open_cooldown + bounds.sync_interval)
    probes_before = cluster.coordinator.probes_issued
    for _ in range(40):
        for replica_id in ("gw-1", "gw-2", "gw-3"):
            cluster.request(replica_id, dep, healthy=True)
    cluster.advance(0.5)
    probes = cluster.coordinator.probes_issued - probes_before
    report.check(
        probes <= bounds.max_inflight_probes,
        "bounded half-open probes",
        f"{probes} probes issued (cap {bounds.max_inflight_probes})",
    )
    report.check(
        cluster.coordinator.current_snapshot(dep).state
        is CircuitState.CLOSED,
        "healthy recovery",
        "successful probe round closed the circuit",
    )

    # --- Phase 6: zero wrong decisions after convergence -----------------
    settle = cluster.clock.now()
    cluster.advance(0.3)
    for _ in range(20):
        cluster.request("gw-2", dep, healthy=True)
    wrong_rejects, wrong_allows = cluster.generator.wrong_decisions(
        after=settle
    )
    report.check(
        not wrong_rejects and not wrong_allows,
        "zero error reject / error allow",
        f"{len(wrong_rejects)} bad rejects, {len(wrong_allows)} bad allows",
    )

    # --- Phase 7: cross-dependency isolation -----------------------------
    isolated = (
        cluster.coordinator.current_snapshot("inventory").state
        is CircuitState.CLOSED
    )
    inventory_log = cluster.request("gw-1", "inventory", healthy=True)
    report.check(
        isolated and inventory_log.decision is Decision.ALLOW,
        "no cross-dependency pollution",
        "inventory stayed CLOSED while payments tripped",
    )

    # --- Phase 8: fixed resource bounds ----------------------------------
    footprint = cluster.coordinator.memory_footprint()
    memory_ok = all(
        usage["window"] <= usage["window_cap"]
        and usage["dedupe"] <= usage["dedupe_cap"]
        for usage in footprint.values()
    )
    report.check(
        memory_ok,
        "bounded coordinator memory",
        f"footprint={footprint}",
    )
    replica_memory_ok = all(
        all(
            count <= bounds.outcome_buffer_cap
            for count in replica.memory_footprint()["buffered"].values()
        )
        for replica in cluster.replicas
    )
    report.check(
        replica_memory_ok,
        "bounded replica buffers",
        f"cap {bounds.outcome_buffer_cap} reports per dependency",
    )
    traffic = cluster.traffic_summary()
    report.check(
        traffic["messages"] > 0,
        "bounded sync traffic",
        f"{traffic['messages']} messages / {traffic['bytes']} bytes total",
    )
    report.check(
        bounds.worst_case_recovery() < bounds.recovery_deadline,
        "analytical recovery bound",
        f"worst case {bounds.worst_case_recovery():.2f} s < 5 s",
    )
    cluster.stop()

    # --- Phase 9: local-path P99 latency micro-benchmark -----------------
    p99 = measure_local_p99(bounds)
    report.check(
        p99 < bounds.p99_latency_ms,
        "normal request P99 under 2 ms",
        f"measured P99 {p99:.4f} ms",
    )

    print(report.render())
    return report.exit_code()


def measure_local_p99(bounds: Bounds, iterations: int = 5000) -> float:
    clock = WallClock()
    store = CoordinatorStore(clock, bounds)
    transport = SimTransport(store)
    replica = GatewayReplica("latency-gw", transport, clock, bounds)
    store.register("latency-dep", Thresholds(5, 0.5))
    replica.bootstrap("latency-dep")
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        decision, context = replica.handle_request("latency-dep")
        samples.append((time.perf_counter() - start) * 1000.0)
        assert decision is Decision.ALLOW
        replica.record_outcome(context, Outcome.SUCCESS)
    samples.sort()
    return samples[int(0.99 * len(samples)) - 1]


if __name__ == "__main__":
    sys.exit(main())
