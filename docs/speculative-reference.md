# GUI-156 — Exact verifier reference

This CPU-only oracle defines the verification contract independently of any
model, accelerator, or KV-cache implementation.

For proposed tokens x[0:K], the draft backend supplies K probability vectors
q_i and the target backend supplies K+1 vectors p_i, all conditioned on the
accepted prefix and the exact speculative path so far. The last p is the
bonus-token distribution. Each backend uses a shared token ID space and the
appropriate sampling transforms; logits are not probability vectors.

- Greedy: match target argmax, emit target argmax at first mismatch, otherwise
  emit bonus; deterministic lowest-index tie break.
- Sampling: accept proposal x_i with min(1, p_i(x_i)/q_i(x_i)). On rejection,
  emit a token sampled from normalized positive residual max(p_i-q_i,0).
- Stop at EOS. A zero-length draft simply emits a target token.
- No later draft tokens or computed distributions can be reused after a
  rejection. The stateful backend must restore/update KV cache at the emitted
  prefix boundary, and must enforce any remaining generation budget.

Exactness pertains to the output distribution, not equality of samples
against a baseline under identical seeds. The implementation uses
floating-point normalization and a Python pseudorandom generator.

## Test

```bash
python3 -m unittest discover -s tests -p test_reference.py -v
```

Unit tests check accept, reject, EOS, invalid vectors, empty draft and bonus;
seeded Monte Carlo checks target marginal and conditional two-token joint
distributions. These are synthetic mathematical tests, not measurements of
Qwen, the NPU or hardware. A future batched backend adapter must be checked
against this oracle, including KV-cache rollback and budget handling.
