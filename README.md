# shared-circuit-breaker-state-validator

Shared circuit breaker state with hot-update and partition safety.

The coordinator in `circuit_breaker/store.py` is the single authority for
every circuit transition. Monotonic fencing tokens reject stale results,
coordinator-issued probe tokens bound half-open traffic, and gateway
replicas keep an O(1) local snapshot plus a bounded outcome buffer.

Run the end-to-end validator:

```bash
python3 run_validator.py
```

Run the test suite (stdlib `unittest`, also pytest-compatible):

```bash
python3 -m unittest discover -s tests -v
```

Protocol invariants, failure-mode mapping and bound derivations are in
`docs/DESIGN.md`.
