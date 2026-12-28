# GUI-156: Full-prefix batched greedy CPU control

`verify_torch_block` runs one causal CPU model forward pass per nonempty
verification step. The callable receives int64 token IDs [1, sequence] and
returns floating logits [1, sequence, vocabulary]. Logits at position
prefix_length - 1 predict the first proposal; each subsequent position
predicts the next proposal or bonus. Lowest-index argmax breaks ties.

The caller supplies the committed prefix and remaining output budget.
The adapter reserves a correction/bonus slot and trims proposals before
inference. It stops at a rejection or EOS and returns only committed
tokens. A zero budget makes no model call. The next invocation recomputes
from the actual emitted prefix; there is no mutable KV cache to restore.

The callable must be deterministic, causal, stateless and in evaluation
mode. Batch-dependent numerical differences in real models may change
argmax near ties; equivalence must be tested separately for each backend.

## Reproduce

With optional PyTorch installed:

```bash
python3 -m unittest discover -s tests -p test_batched_cpu.py -v
python3 -m unittest discover -s tests -v
```

The seeded tests use real CPU embedding, cumulative-sum and projection
operations with synthetic integer-valued weights. They compare 250 complete
generations to an independent sequential greedy path, verify one model call
per block, and cover rejection, suffix discard, EOS, ties and budgets.

This is not a trained transformer, sampled verifier, incremental KV-cache
implementation, latency benchmark, or NPU/DRAM measurement. Full-prefix
recomputation is deliberately simple; actual cache crop/commit behavior and
trained-model numerical equivalence remain open.
