# GUI-161: OpenVINO matched replay

`compare_openvino` connects the greedy OpenVINO drafter to the existing
baseline, fixed-depth and adaptive replay report. It checks the SHA-256 of
both local tokenizer files against the target trace manifest before loading
any pipeline. The manifest supplies vocabulary size, context limit and EOS.
The report records `drafter.requested_device`, not the actual execution device.

```python
from pathlib import Path
from speculative.depth import Forecast
from speculative.ov_replay import compare_openvino

# Artificial forecasts, not measurements. Replace with independent calibration.
forecasts = [Forecast((0.99,) * k, 0, 100 + 15 * k, 0, 0, 100, 100, 100)
             for k in range(3)]
report = compare_openvino(
    Path("traces.json").read_bytes(), forecasts, fixed_depths=[1, 2],
    model=Path("draft-export"), target_tokenizer=Path("target-export/tokenizer.json"),
    device="CPU", drafter_revision="replace-with-pinned-export-digest",
    drafter_runtime="replace-with-runtime-version-and-driver-settings",
)
```

Keep exports immutable during replay. The wrapper checks tokenizer hashes
again before each pipeline load, but cannot authenticate model weights,
model/tokenizer binding, runtime configuration or concurrent file changes.
The actual draft model must support the manifest's token space and context.
Each speculative case/policy owns an independent, lazily loaded pipeline.
Empty cases, fully budget-clipped cases and adaptive policies that never
request a positive depth do not compile a pipeline. The first positive
draft request still rechecks the tokenizer fingerprints; subsequent
requests reuse only that replay's pipeline. Active policies still compile
separately, and this is not a timing benchmark. Errors are
propagated; there is no automatic device fallback. The target is replayed,
not executed, and all report costs remain modeled logical bytes and seconds.

Run the simulated runtime integration and report regressions together:

```bash
python3 -m unittest discover -s tests -p 'test*replay*.py' -v
```

The fake runtime uses a synthetic transition table; it checks encoded inputs,
committed prefixes after rejection, EOS, budget clipping, tokenizer mismatch,
state isolation and failure propagation. It does not execute OpenVINO or NPU
hardware. See [hardware gates](ov-drafter.md#hardware-gates) for real validation.
