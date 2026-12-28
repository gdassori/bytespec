# GUI-160: Optional sliding acceptance window

Pass `window=8` (or another positive integer) to
`AcceptanceCalibration` or `ExplorationController` to retain the most recent
eight nonempty completed observations **per requested depth**. The default
`None` preserves cumulative behavior. Eviction subtracts precisely the reached
positions and their accepted-prefix indicators. Empty proposals, baseline
blocks and aborted executions do not evict evidence. This is observation-based
forgetting, not a time-to-live; an inactive depth can retain stale observations
until it is sampled again. The existing exploration policy can refresh it.

Run `python -m unittest discover -s tests -p test_window.py -v`.
The constructed drift test uses 100 fully accepted K=2 blocks, followed by
first-position rejection, a 0.9 prior, prior strength 2, no exploration, and
normalized costs of 1.0 (baseline) and 1.3 (K=2). Fallback occurs after eight
rejected blocks with window=8, versus 456 with cumulative counts. These are
synthetic observations, not measured latencies or hardware performance.
A window of four with the same prior does not trigger fallback: prior
shrinkage dominates the limited evidence. Window size and prior strength
must be calibrated together. Small windows also increase variance; this
example is not held-out validation or a guarantee of improved throughput.

The verifier and cost model are unchanged. Physical NPU, DRAM counters, real
acceptance traces and held-out workload validation remain outstanding.
