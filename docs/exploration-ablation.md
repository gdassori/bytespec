# Paired exploration ablation (GUI-160)

Run `OMP_NUM_THREADS=1 python -m speculative.exploration_ablation` in the
pinned CPU numeric environment. The full synthetic experiment is also executed
in CI. The original controller interval of four completed blocks remains the
default; the comparison tests no exploration, interval four, and interval
eight. The two cost regimes are the original baseline and the previously
identified favorable hypothetical regime (draft effective rate ×4, fixed
block overhead ×100). All other settings and the eight evaluation cases are
unchanged. Each treatment creates fresh controllers and target caches and
reruns all seven policies (336 policy executions across the matrix).

The output contains the ordinary baseline-relative policy summary plus
paired per-case adaptive costs, accepted/proposed tokens, probe counts and
net modeled cost differences versus the same controller with probing disabled.
A positive difference means exploration was more expensive; a negative
difference means it was beneficial. Fixed-depth results and emitted tokens
must be identical across treatments. The net effect includes changed
subsequent decisions due to learning, not just immediate probe overhead.

This is a diagnostic ablation on the previously used synthetic cases, not a
held-out comparison or a recommended production cadence. Disabling probing
can prevent recovery after a workload shift. Actual GenAI execution, target
hardware timings, physical DRAM and contention measurements remain separate
requirements. No controller default is changed.
