# GUI-162: Cold-block MoE expert traffic accounting

The reference model consumes per-layer expert IDs for each position actually
evaluated by the target, including positions later rejected. Expert identities
are layer-local; byte sizes include packed weights and metadata. No routing
decisions are changed. This is an offline accounting tool, not a profiler.

For each layer, report assignment count, unique expert count, and two
hypothetical expert-weight transfer scenarios:

- Unshared: sum weight bytes over all assignments.
- Cold-block union: sum weight bytes once per distinct expert in that layer.

Add explicit whole-block non-expert and drafter byte estimates to the union
cost; callers must include KV reads/writes, rollback or correction work, shared
experts and other traffic if applicable, without double counting. Costs must
cover the same accounting window. Divide by actual emitted tokens including
any bonus or replacement. The accepted-draft denominator is separately
reported and undefined when none are accepted. Aggregate ratios by summing
bytes and emitted tokens rather than averaging per-block ratios.

Example: routes [0,1] then [1,2], with sizes 10,20,30 bytes, cost 80 bytes
without reuse or 60 with perfect within-block reuse. A second layer with
expert 0 (100 bytes) used twice adds 200 or 100 bytes respectively. If the
other and draft costs total 40 bytes and two tokens are emitted, the union
scenario costs 100 modeled bytes per emitted token.

These scenarios are not measured DRAM traffic or universal physical bounds.
Inter-block residency, partial loads, refetches, padding, cache policies,
recomputation and contention can invalidate the assumptions. Unshared work
on a rejected speculative path is not a matched autoregressive baseline.
No throughput improvement is inferred from this accounting alone.

Run: `python3 -m unittest discover -s tests -p test_traffic.py -v`.

Next: capture actual routing traces and compare the estimates with validated
DRAM counters over equivalent windows. Keep this issue open until those
measurements and matched workload comparisons exist.

Related work (external research, not ByteSpec results):
[EcoSpec, July 2026](https://arxiv.org/abs/2607.12696);
[Efficient Mixture-of-Experts with Speculative Decoding via Expert Coactivation,
December 2026](https://machinelearning.apple.com/research/efficient-mixture-experts-speculative-decoding).
