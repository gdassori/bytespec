# Matched prompt-lookup replay report

`compare_prompt_lookup` compares baseline, fixed depths and adaptive prompt
lookup on the same validated greedy trace manifest. It runs offline on CPU
and produces a versioned, JSON-serializable report. No model or NPU executes.

```python
import json
from pathlib import Path
from speculative.depth import Forecast
from speculative.replay_report import compare_prompt_lookup

# Artificial costs and priors for illustration, not hardware measurements.
forecasts = [Forecast((0.99,) * k, 0, 100 + 15 * k, 0, 0, 100, 100, 100)
             for k in range(3)]
report = compare_prompt_lookup(Path("traces.json").read_bytes(), forecasts,
                               fixed_depths=[1, 2], window=8, max_zero_accepts=3)
Path("report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
```

The report preserves the manifest digest, declared provenance, target,
tokenizer and runtime labels, forecasts and controller/drafter settings.
Each case is replayed with fresh state for each policy, and output equality
with the reference is mandatory. Aggregate summaries are available overall
and for each workload present in the manifest. Rates are ratios of pooled
numerators and denominators, not averages of per-case rates; zero-denominator
rates are null. Conditional position counts pool only reached positions.
Requested-depth counts include baseline and clipped blocks. Costs charge the
whole requested block, even for short proposals and early EOS, as in replay.

Keep calibration and evaluation datasets separate; the runner cannot verify
that priors and costs were independently chosen. Record the code revision
alongside the report. Prompt lookup only: a CPU/NPU model-drafter comparison
requires separate runtime and artifact validation. The recorded provenance
label is not authentication. Modeled logical bytes and seconds are not DRAM
counter measurements or elapsed inference time.

Reproduce the combined CPU regressions (synthetic traces):

```bash
python3 -m unittest discover -s tests -p 'test_replay_report.py' -v
python3 -m unittest discover -s tests -p 'test_trace_manifest.py' -v
python3 -m unittest discover -s tests -p 'test_adaptive_replay.py' -v
```
