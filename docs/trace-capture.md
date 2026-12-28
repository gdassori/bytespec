# Sequential greedy trace capture

`capture_manifest` records one next-token decision per emitted token from a
stateless full-prefix callback. It validates every request before inference,
retains the original generation budget, stops at EOS or the context limit,
and returns a validated v1 manifest with deterministic JSON encoding. No
speculative proposals, target KV cache, or timing instrumentation are used.

For an optional local CPU control, `capture_torchscript` executes a trusted
TorchScript artifact using PyTorch. Its forward interface must accept CPU
int64 token IDs `[1, sequence]` and return finite floating next-token logits
`[1, vocab_size]`. The model must be stateless and support every requested
prefix length. The adapter runs in evaluation/inference mode, selects the
first index on ties, and hashes the exact model and tokenizer bytes. It does
not implement chat templates, tokenization, logit processors, or sampling.

```python
from pathlib import Path
from speculative.trace_capture import TraceRequest, capture_torchscript

# Replace these IDs and limits with those for your own trusted artifacts.
raw = capture_torchscript(
    [TraceRequest("code-001", "code", (1, 2), 32)],
    model_bytes=Path("target.pt").read_bytes(),
    tokenizer_bytes=Path("tokenizer.json").read_bytes(),
    provenance="recorded_sequential_greedy",
    vocab_size=32000, context_limit=512, eos=2,
)
Path("traces.json").write_bytes(raw)
```

Only load trusted TorchScript artifacts; they are executable, and PyTorch's
TorchScript API is deprecated. This is a narrow optional CPU control, not a
recommended export path for the production NPU drafter. The caller must
verify the tokenizer artifact and pretokenized IDs actually correspond to the
model; a fingerprint alone cannot establish that. If the artifact depends
on multiple tokenizer files, provide a canonical bundle containing all of
them. Use `synthetic` provenance for toy models and artificial token arrays.
Use `recorded_sequential_greedy` only for actual intended target-model traces
with matched inference semantics. CPU/runtime thread settings are recorded,
but numerical reproducibility across environments is not guaranteed.

Run `python3 -m unittest discover -s tests -p 'test_trace_capture.py' -v`.
The optional test runs a real CPU tensor model with hand-authored weights and
synthetic token IDs, not a trained language model or a representative MoE
workload. No physical NPU, DRAM traffic or inference speedup is measured.
