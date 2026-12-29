# Stochastic probe-budget replay

Run from the repository root:

```bash
python3 -m speculative.stochastic_budget_replay > stochastic-budget-replay.json
python3 -m unittest discover -s tests -p test_stochastic_budget_replay.py -v
```

The existing synthetic greedy replay uses a constant drafter proposing token
2 and a target trace with tokens 2 (match) or 3 (mismatch). This experiment
samples the target trace before running any policy. Each seed and case
uses exactly the same trace for all nine policies; controllers start fresh.

The frozen design is 240 tokens, eight seeds (0 through 7), stationary
match probabilities 0.2, 0.5 and 0.8, and persistence 0 or 0.85. Start with
a Bernoulli match and retain the previous state with the persistence
probability, otherwise independently redraw the Bernoulli match. This
preserves the marginal probability in expectation while inducing bursts.
Realized match fractions and transition counts are reported for each seed.
The match probability is not the measured conditional acceptance rate at
a speculative position; selection and early rejection can change that rate.

The forecasts, nine policies and modeled block costs are the same as in
[the regime replay](budget-regime-replay.md). Each policy must emit the
exact target trace. The pooled speedup is total K=0 modeled cost divided
by total policy modeled cost, not the arithmetic mean of seed speedups.
Per-seed speedups and their observed range are retained; these are not
confidence intervals or estimates of real deployment performance.

This is a fixed exploratory synthetic experiment, not a held-out model
evaluation. The parameters are illustrative, not tuned to hardware or
trained model traces. No NPU execution, measured runtime, or physical
DRAM traffic is claimed. No default controller settings change.
