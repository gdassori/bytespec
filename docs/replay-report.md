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
alongside the report. The recorded provenance label is not authentication.
Modeled logical bytes and seconds are not DRAM counter measurements or
elapsed inference time.

## External greedy drafters

The same report and policy loop are available through `compare_drafter`.
For example, with a compatible local OpenVINO export and target tokenizer:

```python
from hashlib import sha256
from pathlib import Path
from speculative.ov_drafter import load_drafter
from speculative.replay_report import compare_drafter
from speculative.trace_manifest import load_manifest

raw = Path("traces.json").read_bytes()
manifest = load_manifest(raw)
tokenizer = Path("target-export/tokenizer.json")

def factory():
    return load_drafter(
        Path("draft-export"), tokenizer, device="CPU",
        vocab_size=manifest.vocab_size, context_limit=manifest.context_limit,
        eos=manifest.eos,
    )

# Replace the labels with the exact artifact digest and runtime/driver
# settings; forecasts must be independently calibrated for this drafter.
report = compare_drafter(
    raw, forecasts, fixed_depths=[1, 2], drafter_factory=factory,
    drafter_revision="replace-with-pinned-export-digest",
    drafter_runtime="replace-with-runtime-version-and-requested-device",
    drafter_tokenizer_sha256=sha256(tokenizer.read_bytes()).hexdigest(),
)
```

The example requires local artifacts and a compatible runtime; it has not
been executed against OpenVINO. Use a canonical tokenizer fingerprint matching
the manifest and verify actual model/tokenizer binding (see
[OpenVINO drafter](ov-drafter.md)). The runner checks declared fingerprint
equality, not artifact authenticity or the actual execution device.
A factory receives no case or continuation and must provide isolated mutable
state for each speculative case/policy; shared immutable weights are fine.
The autoregressive baseline does not construct a drafter. Repeated factory
calls may load or compile the model again, including for empty traces; no
construction or inference time is measured by this report. Releasing the
runner's reference does not guarantee immediate device resource reclamation.
Errors are propagated rather than silently switching devices or producing a
partial report. The target is always an offline trace. Even when the drafter
executes a model on CPU or NPU, these are modeled-cost comparisons, not
end-to-end inference measurements.

Reproduce the combined CPU regressions (synthetic traces):

```bash
python3 -m unittest discover -s tests -p 'test_replay_report.py' -v
python3 -m unittest discover -s tests -p 'test_external_replay_report.py' -v
python3 -m unittest discover -s tests -p 'test_trace_manifest.py' -v
python3 -m unittest discover -s tests -p 'test_adaptive_replay.py' -v
```
