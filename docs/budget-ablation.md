# Modeled probe-credit ablation (GUI-160)

Run `OMP_NUM_THREADS=1 python -m speculative.budget_ablation` in the
pinned CPU numeric environment. Four new frozen synthetic seeds (202611–202614)
are evaluated with correlated and independent untrained drafters. The
two cost regimes match the previous exploration ablation. Each case
reruns five fixed-depth and two adaptive policies with fresh caches and
controllers under six treatments:

- Exploration disabled.
- Every four completed blocks, unlimited credit (original default).
- Every four completed blocks, gross credit fractions 0, 0.125, 0.5, 1.0.

This is 672 policy executions, including repeated fixed controls.
All treatments must emit identical tokens to the greedy oracle, and
fixed controls must be identical across treatments. Zero credit must
produce no probes. The report retains individual matched deltas against
the disabled treatment and aggregate baseline-relative modeled costs.
A positive delta means greater modeled cost, not observed latency.

The credit is normalized to the contemporaneous baseline block forecast;
the experiment does not bound physical latency, DRAM traffic or failed
attempts. These are fresh synthetic cases, not held-out trained-model
traces, and do not simulate explicit workload switches. Results cannot
establish a production default or physical 255H throughput. The default
controller and previous ablation remain unchanged.
