# GUI-160: Causal acceptance calibration

`AcceptanceCalibration` augments the existing serialized-cost depth selector.
Keep separate instances for different drafter/model/settings and workload
strata. For each block, choose a depth from priors before proposing tokens;
after verification, record the requested depth, actual proposal count and
accepted prefix length. The estimator never reads future target tokens.

```python
from speculative.calibration import AcceptanceCalibration
from speculative.depth import Forecast

calibration = AcceptanceCalibration(prior_strength=8)
# Illustrative inputs, not measured hardware costs.
priors = [Forecast((), 0, 100, 0, 0, 100, 100, 100),
          Forecast((0.8, 0.8), 20, 110, 0, 0, 100, 100, 100)]
choice = calibration.choose(priors, remaining_tokens=16)
# Only after executing and verifying a chosen block:
calibration.observe(choice.depth, choice.depth, 0)  # synthetic rejection
```

For position i, the denominator includes only proposals that reached i.
A rejection contributes one failure, not failures for its discarded tail.
Missing positions contribute no evidence. Separate requested depths avoid
pooling observations across potentially different proposal policies. The
smoothed estimate is `(accepted + strength * prior) / (reached + strength)`.
The prior and the strength are explicit modeling choices, not confidence
bounds. Costs and budget handling are unchanged from `depth.py`.

Limitations: this is a cumulative estimator, not a drift detector, exploration
policy, or cost calibrator. K=0 yields no new acceptance evidence; a controller
must schedule explicit exploration to recover from fallback. Short proposals
can be selection-biased; these estimates are conditional on being proposed,
and the current cost model assumes a full block plus a correction/bonus, with
no EOS or concurrent execution adjustment. Do not equate modeled cost or
replay statistics with measured device throughput or physical DRAM traffic.
Held-out workload comparisons and actual 255H measurements remain outstanding.

Run: `python -m unittest discover -s tests -p test_calibration.py -v`.
