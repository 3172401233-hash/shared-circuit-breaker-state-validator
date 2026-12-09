"""Fixed resource and timing bounds.

Every bound is a deliberately small, auditable constant.  The validation
suite asserts that traffic, memory and probes never exceed the values
declared here, and that recovery finishes inside the required 5 s budget.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Bounds:
    # Timing budget (seconds).
    sync_interval: float = 0.2
    open_cooldown: float = 1.5
    probe_timeout: float = 1.0
    recovery_deadline: float = 5.0

    # Per (replica, dependency) bounded buffers.
    outcome_buffer_cap: int = 64
    cache_ttl: float = 0.2

    # Coordinator-side bounded structures per dependency.
    sliding_window_cap: int = 256
    dedupe_cap: int = 256
    max_probe_round: int = 3

    # Data-plane traffic cap per replica per dependency (messages / second).
    # Each 0.2 s period emits at most one flush and one snapshot sync
    # (10 messages/s steady state); two additional boundary messages are
    # allowed for the first/last partial window.
    max_control_messages_per_sec: int = 12

    # Normal-request local path latency budget (milliseconds).
    p99_latency_ms: float = 2.0

    # At most one half-open probe round may be in flight at any time and a
    # round never exceeds ``max_probe_round`` probes.
    @property
    def max_inflight_probes(self) -> int:
        return self.max_probe_round

    def worst_case_recovery(self) -> float:
        """Worst-case seconds from partition heal to a converged decision."""
        # One sync interval to re-attach and learn the authoritative snapshot,
        # one cooldown, one probe round and its timeout.
        return (
            self.sync_interval
            + self.open_cooldown
            + self.probe_timeout
        )
