# GUI-155 — Matched contention experiment

Run on the physical machine only after the strict device probe succeeds.
Use AC power, a fixed power profile, close other compute loads, record ambient
and thermal conditions, and allow cooldown between independent sessions.

```bash
python benchmarks/run_contention.py --width 4096 --size-mib 256 \
    --seconds 2 --rounds 3 --note "AC power; otherwise idle" \
    --output results/contention-copy.json
python benchmarks/run_contention.py --cpu-workload matmul --width 4096 \
    --seconds 2 --rounds 3 --note "AC power; otherwise idle" \
    --output results/contention-matmul.json
```

The first experiment uses a preallocated CPU NumPy copy and identical batch-1
FP16 synthetic MatMul graphs on GPU and NPU. The second uses the MatMul on all
three devices. An explicit subset such as `--devices CPU GPU` is supported.
All graphs are compiled before timing, and the accelerator execution device
must match the requested device. No automatic fallback is accepted.

Every round includes each solo, pair and triple case, in seeded randomized
order. Each case warms up first; workers share a barrier and monotonic-clock
measurement window. Only requests wholly inside that window contribute to
latency and throughput; the last partial request is excluded. Throughput
ratios use the matching solo case from the same round. Absolute request
intervals relative to window start are retained alongside medians and
nearest-rank p95. A concurrent case with no observed overlap is not successful.
CPU copy logical bytes count source plus destination; no bytes are attributed
to accelerator weight traffic. Validation runs after warmup and each timed
window (not after every request). A failed validation invalidates the run.

The overlap metric shows overlap of **host synchronous calls**, not actual
device execution, DRAM accesses or power usage. Driver serialization is
possible. The graphs repeatedly use fixed weights and inputs, so caching can
dominate. NumPy copy is not identical to the C++ streaming microbenchmark.
The rates include host scheduling and Python loop overhead; do not interpret
them as device peak throughput. Use raw paired rounds and independent sessions
for uncertainty estimates; this initial runner does not calculate confidence
intervals or physical DRAM counters. No hardware-dependent issue is completed
until actual target results are collected. A hung native driver call is not
interruptible by the Python worker; use an external session timeout if needed.

## Offline paired report validation

```bash
python -m benchmarks.summarize_contention --input results/contention-copy.json \
    --output results/contention-copy-summary.json
```

Analyze a raw report only after the parent hardware session and provenance
have been independently checked. This command reads JSON as data; it does not
run workloads or load model files. It checks the complete round/case grid,
workload identity, declared device execution, request intervals, completed
counts, duration, throughput, latency percentiles, logical copy bytes and
host-call overlap. Each ratio is recomputed against the solo control in the
same round. Input SHA-256 binds the summary to the exact original bytes.

The output includes each paired ratio and its descriptive median and range,
plus median absolute request throughput for each case/device. Keep copy and
MatMul configurations separate. Do not interpret the range across three
within-session rounds as a confidence interval. Independent sessions and
their thermal/runtime conditions must be validated before any uncertainty
estimate across sessions. A successful offline consistency check does not
authenticate the producer, establish physical device overlap, measure DRAM
traffic or certify a parent session. Failed or deferred hardware sessions
remain excluded even if a partial raw report passes this check.
