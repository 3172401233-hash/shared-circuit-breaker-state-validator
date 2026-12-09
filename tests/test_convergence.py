"""End-to-end validation of the shared circuit breaker protocol.

Each test maps directly to one of the failure modes or resource budgets
stated in the task.  Tests use the deterministic virtual clock and work
with both ``python -m unittest`` and ``pytest``.
"""

import time
import unittest

from circuit_breaker import (
    Bounds,
    CircuitState,
    Decision,
    GatewayReplica,
    Outcome,
    SimTransport,
)
from circuit_breaker.clock import WallClock
from circuit_breaker.harness import Cluster
from circuit_breaker.store import (
    CoordinatorStore,
    ReportStatus,
    Thresholds,
)


def build_cluster(replica_ids=("gw-1", "gw-2", "gw-3")):
    cluster = Cluster(replica_ids=replica_ids)
    cluster.add_dependency(
        "payments", Thresholds(min_volume=5, failure_rate=0.5)
    )
    cluster.add_dependency(
        "inventory", Thresholds(min_volume=4, failure_rate=0.75)
    )
    return cluster


class HotUpdateTests(unittest.TestCase):
    def test_threshold_hot_update_converges_to_one_epoch(self):
        cluster = build_cluster()
        try:
            # Replicas start on epoch 1.
            for replica in cluster.replicas:
                self.assertEqual(
                    replica.cached_snapshot("payments").epoch, 1
                )

            # New, stricter threshold is installed while traffic flows.
            cluster.update_threshold(
                "payments", Thresholds(min_volume=3, failure_rate=0.3)
            )
            cluster.advance(cluster.bounds.sync_interval * 1.1)

            self.assertEqual(cluster.oracle.unique_epoch("payments"), 2)
            self.assertIsNotNone(cluster.oracle.unique_state("payments"))

            # A report stamped with the old fencing token must be rejected,
            # proving old- and new-threshold writers cannot interleave.
            store = cluster.coordinator
            record = store._records["payments"]
            response = store.report("gw-1", {
                "dependency": "payments",
                "request_id": "stale-1",
                "timestamp": cluster.clock.now(),
                "fencing": record.fencing - 1,
                "success": True,
                "probe": False,
                "probe_token": None,
            })
            self.assertEqual(
                response["status"], ReportStatus.STALE_FENCING.value
            )
        finally:
            cluster.stop()

    def test_new_threshold_decision_is_deterministic(self):
        cluster = Cluster(replica_ids=("gw-1",))
        try:
            cluster.add_dependency(
                "payments", Thresholds(min_volume=5, failure_rate=0.5)
            )
            # Two failures in six samples: below the old 0.5 trip line,
            # above the new stricter 0.3 rule once min volume drops to 3.
            for healthy in (False, True, True, True, False, True):
                cluster.request("gw-1", "payments", healthy=healthy)
            cluster.by_id("gw-1").periodic_sync("payments")
            samples, failures = cluster.coordinator.window_stats("payments")
            self.assertEqual((samples, failures), (6, 2))
            self.assertEqual(
                cluster.coordinator.current_snapshot("payments").state,
                CircuitState.CLOSED,
            )
            cluster.update_threshold(
                "payments", Thresholds(min_volume=3, failure_rate=0.3)
            )
            self.assertEqual(
                cluster.coordinator.current_snapshot("payments").state,
                CircuitState.OPEN,
            )
        finally:
            cluster.stop()

    def test_two_successive_updates_keep_older_writers_fenced_out(self):
        cluster = Cluster(replica_ids=("gw-1", "gw-2"))
        try:
            dep = "payments"
            cluster.add_dependency(dep, Thresholds(5, 0.5))
            first_fencing = cluster.coordinator.current_snapshot(dep).fencing
            cluster.update_threshold(dep, Thresholds(4, 0.5))
            cluster.update_threshold(dep, Thresholds(3, 0.4))
            cluster.advance(cluster.bounds.sync_interval * 1.2)

            self.assertEqual(cluster.oracle.unique_epoch(dep), 3)
            current = cluster.coordinator.current_snapshot(dep)
            self.assertGreater(current.fencing, first_fencing)

            for stale_fencing in (first_fencing, current.fencing - 1):
                response = cluster.coordinator.report("gw-1", {
                    "dependency": dep,
                    "request_id": f"stale-{stale_fencing}",
                    "timestamp": cluster.clock.now(),
                    "fencing": stale_fencing,
                    "success": True,
                    "probe": False,
                    "probe_token": None,
                })
                self.assertEqual(
                    response["status"],
                    ReportStatus.STALE_FENCING.value,
                )
        finally:
            cluster.stop()


class StaleOverwriteTests(unittest.TestCase):
    def test_old_success_cannot_overwrite_new_failure(self):
        cluster = build_cluster(("gw-1",))
        try:
            store = cluster.coordinator
            dep = "payments"
            for _ in range(6):
                cluster.request("gw-1", dep, healthy=False)
            cluster.advance(0.25)
            self.assertEqual(
                store.current_snapshot(dep).state, CircuitState.OPEN
            )
            open_fencing = store.current_snapshot(dep).fencing

            # A delayed success from the previous generation arrives late.
            response = store.report("gw-1", {
                "dependency": dep,
                "request_id": "late-success",
                "timestamp": cluster.clock.now() - 0.5,
                "fencing": open_fencing - 1,
                "success": True,
                "probe": False,
                "probe_token": None,
            })
            self.assertEqual(
                response["status"], ReportStatus.STALE_FENCING.value
            )
            self.assertEqual(
                store.current_snapshot(dep).state, CircuitState.OPEN
            )
        finally:
            cluster.stop()

    def test_unknown_probe_token_is_rejected(self):
        cluster = build_cluster(("gw-1",))
        try:
            dep = "payments"
            for _ in range(6):
                cluster.request("gw-1", dep, healthy=False)
            cluster.advance(2.0)
            snapshot = cluster.coordinator.current_snapshot(dep)
            self.assertEqual(snapshot.state, CircuitState.HALF_OPEN)
            response = cluster.coordinator.report("gw-1", {
                "dependency": dep,
                "request_id": "rogue-probe",
                "timestamp": cluster.clock.now(),
                "fencing": snapshot.fencing,
                "success": True,
                "probe": True,
                "probe_token": snapshot.probe_token + 999,
            })
            self.assertEqual(
                response["status"], ReportStatus.UNKNOWN_PROBE.value
            )
            self.assertEqual(
                cluster.coordinator.current_snapshot(dep).state,
                CircuitState.HALF_OPEN,
            )
        finally:
            cluster.stop()

    def test_replayed_report_is_idempotent(self):
        cluster = build_cluster(("gw-1",))
        try:
            dep = "payments"
            payload = {
                "dependency": dep,
                "request_id": "idempotent-1",
                "timestamp": cluster.clock.now(),
                "fencing": cluster.coordinator.current_snapshot(dep).fencing,
                "success": False,
                "probe": False,
                "probe_token": None,
            }
            first = cluster.coordinator.report("gw-1", payload)
            second = cluster.coordinator.report("gw-1", dict(payload))
            self.assertEqual(first["status"], ReportStatus.ACCEPTED.value)
            self.assertEqual(second["status"], ReportStatus.ACCEPTED.value)
            samples, _ = cluster.coordinator.window_stats(dep)
            self.assertEqual(samples, 1)
        finally:
            cluster.stop()


class PartitionTests(unittest.TestCase):
    def test_partition_then_heal_converges_without_wrong_traffic(self):
        cluster = build_cluster()
        try:
            dep = "payments"
            cluster.partition("gw-2")
            # Healthy traffic while partitioned: fail-closed rejects happen,
            # but no request is allowed through without authority.
            for _ in range(5):
                log = cluster.request("gw-2", dep, healthy=True)
                self.assertEqual(log.decision, Decision.REJECT)

            heal_at = cluster.clock.now()
            cluster.heal("gw-2")
            cluster.oracle.mark_healed(dep)
            cluster.advance(cluster.bounds.sync_interval * 1.5)

            self.assertIsNotNone(cluster.oracle.unique_state(dep))
            elapsed = cluster.oracle.time_to_converge(dep)
            self.assertIsNotNone(elapsed)
            self.assertLessEqual(
                elapsed, cluster.bounds.recovery_deadline
            )

            # After convergence every healthy request is allowed and every
            # unhealthy one rejected (or at least never wrongly allowed).
            cluster.advance(0.1)
            for _ in range(10):
                log = cluster.request("gw-2", dep, healthy=True)
                self.assertEqual(log.decision, Decision.ALLOW)
            rejects, allows = cluster.generator.wrong_decisions(
                after=heal_at + cluster.bounds.sync_interval * 1.5
            )
            self.assertEqual(rejects, [])
            self.assertEqual(allows, [])
        finally:
            cluster.stop()

    def test_buffered_reports_replay_after_heal_with_bounded_memory(self):
        cluster = build_cluster(("gw-1",))
        try:
            replica = cluster.replicas[0]
            dep = "payments"
            cluster.partition("gw-1")
            # OPEN snapshot is cached, so requests are rejected locally and
            # nothing is buffered; directly exercise the buffer cap via the
            # public API to prove the fixed memory ceiling.
            for index in range(cluster.bounds.outcome_buffer_cap + 10):
                replica.record_outcome({
                    "dependency": dep,
                    "request_id": f"gw-1:{index}",
                    "timestamp": cluster.clock.now(),
                    "fencing": 1,
                    "probe": False,
                    "probe_token": None,
                }, Outcome.FAILURE)
            self.assertLessEqual(
                replica.buffered_count(dep),
                cluster.bounds.outcome_buffer_cap,
            )
            self.assertEqual(replica.buffer_drops, 10)

            cluster.heal("gw-1")
            replica.flush(dep)
            self.assertEqual(replica.buffered_count(dep), 0)
        finally:
            cluster.stop()

    def test_all_replicas_partitioned_then_heal_together(self):
        cluster = build_cluster()
        try:
            dep = "payments"
            for replica_id in ("gw-1", "gw-2", "gw-3"):
                cluster.partition(replica_id)
            cluster.advance(1.0)
            for replica_id in ("gw-1", "gw-2", "gw-3"):
                cluster.heal(replica_id)
            cluster.oracle.mark_healed(dep)
            cluster.advance(cluster.bounds.sync_interval * 2)

            self.assertIsNotNone(cluster.oracle.unique_state(dep))
            self.assertIsNotNone(cluster.oracle.unique_epoch(dep))
            elapsed = cluster.oracle.time_to_converge(dep)
            self.assertIsNotNone(elapsed)
            self.assertLessEqual(
                elapsed, cluster.bounds.recovery_deadline
            )
        finally:
            cluster.stop()


class HalfOpenBurstTests(unittest.TestCase):
    def test_probe_burst_is_bounded_to_one_round(self):
        cluster = build_cluster()
        try:
            dep = "payments"
            for _ in range(6):
                cluster.request("gw-1", dep, healthy=False)
            cluster.advance(2.0)
            self.assertEqual(
                cluster.coordinator.current_snapshot(dep).state,
                CircuitState.HALF_OPEN,
            )
            cluster.advance(0.25)

            probes = 0
            for _ in range(30):
                for replica_id in ("gw-1", "gw-2", "gw-3"):
                    log = cluster.request(replica_id, dep, healthy=True)
                    if log.probe:
                        probes += 1
            cluster.advance(0.5)
            self.assertLessEqual(probes, cluster.bounds.max_inflight_probes)
            self.assertEqual(
                cluster.coordinator.probes_issued,
                cluster.bounds.max_probe_round,
            )
            self.assertEqual(
                cluster.coordinator.current_snapshot(dep).state,
                CircuitState.CLOSED,
            )
        finally:
            cluster.stop()

    def test_failed_probe_round_reopens(self):
        cluster = build_cluster(("gw-1",))
        try:
            dep = "payments"
            for _ in range(6):
                cluster.request("gw-1", dep, healthy=False)
            cluster.advance(2.0)
            cluster.advance(0.25)
            for _ in range(cluster.bounds.max_probe_round):
                cluster.request("gw-1", dep, healthy=False)
            cluster.advance(0.25)
            self.assertEqual(
                cluster.coordinator.current_snapshot(dep).state,
                CircuitState.OPEN,
            )
        finally:
            cluster.stop()


class IsolationTests(unittest.TestCase):
    def test_failure_in_one_dependency_never_pollutes_another(self):
        cluster = build_cluster(("gw-1",))
        try:
            for _ in range(8):
                cluster.request("gw-1", "payments", healthy=False)
            cluster.advance(0.3)
            self.assertEqual(
                cluster.coordinator.current_snapshot(
                    "payments"
                ).state,
                CircuitState.OPEN,
            )
            self.assertEqual(
                cluster.coordinator.current_snapshot(
                    "inventory"
                ).state,
                CircuitState.CLOSED,
            )
            log = cluster.request("gw-1", "inventory", healthy=True)
            self.assertEqual(log.decision, Decision.ALLOW)
        finally:
            cluster.stop()


class BoundsTests(unittest.TestCase):
    def test_coordinator_memory_is_bounded(self):
        cluster = build_cluster(("gw-1",))
        try:
            dep = "payments"
            for index in range(2000):
                cluster.request("gw-1", dep, healthy=(index % 3 == 0))
            cluster.advance(0.3)
            footprint = cluster.coordinator.memory_footprint()
            for name, usage in footprint.items():
                self.assertLessEqual(
                    usage["window"], usage["window_cap"]
                )
                self.assertLessEqual(
                    usage["dedupe"], usage["dedupe_cap"]
                )
        finally:
            cluster.stop()

    def test_recovery_budget_matches_worst_case_derivation(self):
        bounds = Bounds()
        self.assertLess(
            bounds.worst_case_recovery(), bounds.recovery_deadline
        )

    def test_steady_state_control_traffic_is_rate_bounded(self):
        cluster = build_cluster(("gw-1",))
        try:
            dep = "payments"
            start = cluster.transport.messages_delivered
            # Healthy steady state for five seconds; only periodic sync and
            # outcome flushes should hit the coordinator.
            for second in range(5):
                for _ in range(20):
                    cluster.request("gw-1", dep, healthy=True)
                cluster.advance(1.0)
            elapsed = cluster.clock.now()
            delivered = cluster.transport.messages_delivered - start
            rate = delivered / elapsed
            # Bound declared in Bounds.max_control_messages_per_sec.
            self.assertLessEqual(
                rate, cluster.bounds.max_control_messages_per_sec
            )
        finally:
            cluster.stop()

    def test_normal_request_p99_latency_under_two_ms(self):
        bounds = Bounds()
        clock = WallClock()
        store = CoordinatorStore(clock, bounds)
        transport = SimTransport(store)
        replica = GatewayReplica("latency-gw", transport, clock, bounds)
        store.register("payments", Thresholds(5, 0.5))
        replica.bootstrap("payments")

        samples = []
        for _ in range(2000):
            begin = time.perf_counter()
            decision, context = replica.handle_request("payments")
            samples.append((time.perf_counter() - begin) * 1000.0)
            self.assertEqual(decision, Decision.ALLOW)
            replica.record_outcome(context, Outcome.SUCCESS)
        samples.sort()
        p99 = samples[int(0.99 * len(samples)) - 1]
        self.assertLess(p99, bounds.p99_latency_ms)


if __name__ == "__main__":
    unittest.main(verbosity=2)
