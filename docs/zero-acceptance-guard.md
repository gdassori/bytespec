# GUI-160: Optional zero-acceptance guard

Set `max_zero_accepts=3` on `ExplorationController` to exclude a depth
from normal selection after three consecutive nonempty observations at
that depth with zero accepted tokens. The default `None` preserves
existing behavior. Empty proposals, aborted blocks and other depths
neither advance nor reset the streak. A successful bounded probe resets
the streak, but normal selection still requires the modeled speedup.
Probe cadence, cost ceiling and remaining-token constraints are unchanged.
If probes are disabled or unaffordable, a guarded depth stays excluded.

This is a heuristic policy guard, not a statistical confidence bound.
It can suppress a genuinely profitable depth during unlucky runs,
including cases where its predicted block cost is below baseline.
The acceptance estimator and verifier remain unchanged. No target or
draft sampling distribution is modified.

Run `python -m unittest discover -s tests -p test_zero_guard.py -v`.
The constructed strong-prior scenario uses window=1, prior strength
1,000,000, conditional prior 0.99 and synthetic block costs 1.0 and 1.3.
The guarded controller falls back after three zero-acceptance blocks;
the unguarded controller still chooses depth two at that point.
This is not a hardware performance claim. Real trace and cost
calibration, NPU execution and DRAM measurements remain outstanding.
