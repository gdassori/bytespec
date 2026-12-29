# Causal expert-cost calibration (GUI-160)

Opt in with `ExplorationController(expert_cost_window=8)`. The controller
replaces each depth's prior expert-weight byte count with the rounded-up
arithmetic mean of its last eight comparable completed observations.
Unobserved depths retain their supplied priors. Acceptance calibration,
other stage costs and effective bandwidths remain separate. The default
controller behavior is unchanged.

With the synthetic CPU MoE verifier:

```python
decision = controller.choose(priors, remaining_tokens=remaining)
k = decision.estimate.depth
# The drafter sees only committed context and k.
try:
    proposed = drafter.propose(prefix, k, remaining) if k else ()
    trace = cache.verify_with_traffic(proposed, remaining=remaining, eos=eos)
except BaseException:
    controller.abort()
    raise
controller.observe(
    proposed=len(proposed),
    accepted=trace.result.accepted_draft_tokens,
    observed_expert_bytes=(
        None if trace.result.terminated else trace.union_expert_bytes
    ),
)
```

This example assumes the caller has reserved a correction/bonus slot and
clipped the remaining budget to available context, as required by the
controller. Do not mix models, configurations or accounting conventions in
one controller. Only report successful complete blocks, with the same
cold-pass logical expert-weight convention as the priors. A rejected
suffix still contributes to evaluated bytes; rollback cannot refund work.
Terminal blocks (including accepted EOS) should omit cost evidence, and
short proposals are excluded automatically. K=0 observations calibrate
the baseline; explicit zero is valid, whereas None is missing evidence.
If all other modeled costs are zero, retain the prior rather than predict
zero execution time. Windows are limited to 1,000,000 observations per
depth and byte observations must fit a nonnegative signed 64-bit integer.

The mean is not a confidence bound. Selection bias, censoring, a small
sample, or workload drift can make estimates inaccurate. A depth excluded
by the modeled exploration ceiling cannot gather further samples until
it becomes affordable again. Forecasts still model serialized stage costs,
not measured time. This mechanism neither measures DRAM traffic nor
demonstrates CPU/NPU throughput. Recorded model traces and held-out policy
comparisons with independently selected settings remain required.

Run `python -m unittest discover -s tests -p test_expert_cost_calibration.py -v`.
The tensor test uses real CPU operations and synthetic weights; it is not
a physical target-laptop benchmark.
