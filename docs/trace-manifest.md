# Offline greedy trace manifest v1

A manifest is UTF-8 JSON, containing token IDs from a sequential greedy
target run (or an explicitly synthetic fixture). The loader rejects unknown
fields, duplicate keys and case IDs, invalid tokens, misplaced EOS, and
traces that stop before the declared budget without EOS.

Example (synthetic only; the fingerprint below is a placeholder):

```json
{
  "version": 1,
  "provenance": "synthetic",
  "target_revision": "fixture-v1",
  "tokenizer_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "runtime": "fixture generator v1",
  "vocab_size": 10,
  "context_limit": 8,
  "eos": 9,
  "cases": [
    {
      "id": "code-001",
      "workload": "code",
      "prompt": [1],
      "continuation": [2, 9],
      "max_new_tokens": 6
    }
  ]
}
```

For recorded data use provenance `recorded_sequential_greedy`; specify an
immutable target artifact/revision (including quantization), the tokenizer
fingerprint, and the runtime version, backend and generation settings.
The producer is responsible for these labels and for ensuring that token
IDs are in the target vocabulary. The loader does not authenticate these
claims, verify the tokenizer files, or prove that the target ran. The
SHA-256 of the exact input bytes identifies the manifest, not the model.

The workload is one of code, math, or prose. All cases share one target,
tokenizer, context limit and EOS. Different configurations require separate
manifests. Each case must have a nonempty prompt, and the continuation must
exhaust the lesser of the generation and context budgets or end in EOS.
Do not replace the declared budget with the observed continuation length.

```python
from pathlib import Path
from speculative.trace_manifest import load_manifest
from speculative.replay import replay

manifest = load_manifest(Path("traces.json").read_bytes())
for case in manifest.cases:
    baseline = replay(**manifest.replay_kwargs(case))
    assert baseline.emitted == case.continuation
    print(manifest.source_sha256, case.id, manifest.provenance, baseline.summary())
```

Use the same manifest for fixed and adaptive comparisons, instantiate fresh
drafter/controller state for each independent run, and freeze forecasts
before evaluation. Never give the continuation to the drafter. Preserve the
manifest hash, case ID and provenance in results. Keep calibration cases
separate from evaluation cases; the loader does not enforce split isolation.

Reproduce: `python3 -m unittest discover -s tests -p 'test_trace_manifest.py' -v`.
The fixtures are synthetic token arrays, not genuine code/math/prose model
outputs. No measured latency, NPU execution or DRAM traffic is implied.
