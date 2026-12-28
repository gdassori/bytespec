# GUI-160: Bounded exploration

The existing acceptance calibration can get stuck at K=0 because baseline
blocks supply no draft acceptance observations. `ExplorationController` wraps
it with deterministic periodic probes of alternative positive depths.

```python
from speculative.exploration import ExplorationController

controller = ExplorationController(interval=8, max_probe_cost_ratio=2.0)
# priors contains one Forecast per depth, including K=0.
choice = controller.choose(priors, remaining_tokens=remaining)
# Execute and verify choice.estimate.depth, then record actual counts:
controller.observe(proposed=actual_proposal_count, accepted=accepted_prefix_length)
```

The controller accepts at most one outstanding decision; abort a failed block
without recording acceptance evidence. Completed blocks alone advance the
schedule. Every eighth completed-block slot may probe a nonpreferred positive
depth, in ascending cyclic order, if it fits the generation budget and its
modeled whole-block time is at most twice the baseline block time. The ordinary
1.05x predicted-speedup guard applies on non-probe slots. `interval=None`
disables exploration. Both policy parameters are explicit defaults, not tuned
hardware values. The controller does not change the proposal or verifier law.

The cap is on **modeled time**, not wall time, and the cadence bounds completed
exploratory blocks, not retry attempts or the fraction of total runtime. An
abort does not consume a completed slot. Cumulative acceptance smoothing can
still recover slowly after long periods of rejection. No drift detection,
actual cost calibration, EOS cost adjustment, or overlap modeling is provided.

## Synthetic policy comparison

Run `python -m unittest discover -s tests -p test_exploration.py -v`.
The hand-designed replay in the tests uses 240 emitted tokens, K=0 block cost
1.0, K=2 block cost 1.3, a 0.1 prior, prior strength 2, and all-reject blocks
until token 40 followed by all-accept blocks. Every policy sees only its own
completed outcomes. Fixed depths fall back when the remaining budget is too
small. Costs are normalized synthetic units, not hardware measurements.

| Policy | Total modeled cost |
| --- | ---: |
| Baseline K=0 | 240.0 |
| Fixed K=2 | 139.8 |
| Adaptive without exploration | 240.0 |
| Adaptive with exploration every 8 blocks | 136.1 |

This constructed example demonstrates recovery, not general superiority or
held-out validation. The tests also include always-favorable and always-poor
regimes to demonstrate the trade-off. On-device and independent workload
comparisons remain required.
