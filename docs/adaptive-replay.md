# Matched adaptive greedy replay

The replay harness can compare K=0, fixed K, and a causal
`ExplorationController` using the same sequential greedy token trace.
It is an offline acceptance and **modeled cost** experiment, not a measured
inference benchmark.

```python
from speculative.depth import Forecast
from speculative.exploration import ExplorationController
from speculative.replay import replay

# Artificial costs and priors for illustration only.
forecasts = [
    Forecast((), 0, 100, 0, 0, 100, 100, 100),
    Forecast((0.99,), 0, 115, 0, 0, 100, 100, 100),
    Forecast((0.99, 0.99), 0, 130, 0, 0, 100, 100, 100),
]

class ConstantDrafter:
    def propose(self, prefix, depth, remaining):
        return (2,) * depth

common = dict(vocab_size=10, context_limit=6, eos=9, max_new_tokens=20,
              forecasts=forecasts, drafter=ConstantDrafter())
prompt, continuation = (1,), (2,) * 5
baseline = replay(prompt, continuation, depth=0, **common)
fixed = replay(prompt, continuation, depth=2, **common)
adaptive = replay(prompt, continuation,
                  controller=ExplorationController(interval=None), **common)
assert baseline.emitted == fixed.emitted == adaptive.emitted
for result in (baseline, fixed, adaptive):
    print(result.summary())
```

All three emit five tokens. The synthetic baseline charges 500 modeled
logical bytes; both speculative policies charge 245 at requested depths
2 and 1. This is not a DRAM measurement or a speedup claim.

- Supply forecasts for all depths from zero through the fixed K, including
  depths that may be used at the budget boundary. Adaptive replay permits
  sparse candidate depths and always requires K=0.
- Choose priors and costs before evaluating a trace; never derive them from
  its future outcomes. Use a fresh controller and equivalent drafter state
  for independent comparisons. A reused controller intentionally carries
  previous completed observations.
- Each completed block records its requested depth and modeled whole-block
  cost, even if the draft is short, rejected, or ends at EOS. This is a
  consistent charging convention, not a measured cost of that execution.
  Conditional acceptance is updated only after the actual matching prefix
  is known. If a proposal fails validation, the pending adaptive decision
  is aborted; earlier completed blocks remain in the controller.
- Without forecasts, the original fixed-depth replay and summary remain
  available. With forecasts, the summary adds requested depths, exploratory
  blocks, modeled seconds and logical bytes, and modeled seconds per
  emitted token. Costs are not elapsed wall time.
- The verifier still assumes a sequential greedy trace and an identical
  tokenizer. No actual model execution, KV-cache behavior, NPU performance,
  counter-based DRAM traffic or held-out workload results are implied.

Reproduce the CPU integration and replay regressions:

```bash
python3 -m unittest discover -s tests -p 'test_adaptive_replay.py' -v
python3 -m unittest discover -s tests -p 'test_replay.py' -v
```

The next validation step is to pin target/drafter revisions and collect
independent code, math and prose traces with separately calibrated costs.
