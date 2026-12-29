# Probe budget under synthetic acceptance drift

Run the deterministic replay from the repository root:

```bash
python3 -m speculative.budget_regime_replay > budget-regime-replay.json
python3 -m unittest discover -s tests -p test_budget_regime_replay.py -v
```

The existing offline greedy verifier consumes a synthetic target continuation.
A constant drafter always proposes token 2. Favorable phases contain token 2;
unfavorable phases contain token 3. The drafter does not know the phase or
the future target tokens. Changes occur at emitted-token offsets, not at
policy-dependent block counts. A block can cross a phase boundary; the
verifier handles partial acceptance normally.

The frozen scenarios include both directions of change, repeated changes,
and stationary positive and negative controls. Every scenario compares
three fixed depths (0, 1, 2), no exploration, unlimited exploration,
and gross probe-credit fractions 0, 0.125, 0.5 and 1.0. All adaptive
controllers start fresh, with acceptance prior 0.1, prior strength 2,
per-depth window 8, interval 4 when enabled, and a 4x probe cost ceiling.
Every policy must reproduce the complete target continuation exactly.

The block cost assumptions are 1, 1.15 and 1.3 modeled seconds,
respectively. These are illustrative constants, not runtime estimates.
The speedup is normalized to the actual K=0 replay cost.

Per-phase totals assign an entire block to the phase in which it starts.
The emitted tokens attributed to a phase can therefore differ from its
length; phase sums must equal whole-trace totals. The reported first
matching normal decision delay is the offset of the first **non-probe**
block with positive depth in a favorable phase, or depth zero in an
unfavorable phase, relative to the phase start. The final token is excluded
because the budget forces K=0 even when the policy would prefer to draft.
A null value means no such eligible block started. This is a first-hit statistic, not sustained recovery,
and fixed-depth policies can satisfy it trivially. It does not imply
that the policy detected the regime.

This is a deliberately extreme acceptance-drift experiment, without
trained models, EOS, real bandwidth changes, or physical timing.
It does not establish a default budget, NPU feasibility, DRAM traffic,
or a hardware speedup.
