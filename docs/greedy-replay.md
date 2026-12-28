# GUI-161: Greedy trace replay

Use one sequential greedy target trace to compare baseline (depth zero), prompt
lookup, and separate CPU/NPU drafter instances through the same proposal API.
Only committed tokens and the original generation budget reach the drafter.
The continuation must either exhaust that budget (bounded by context) or end
at the configured EOS. This avoids revealing early EOS by shortening the draft
budget to the observed output length.

```python
from speculative.prompt_lookup import PromptLookupDrafter
from speculative.replay import replay

config = dict(vocab_size=10, context_limit=64, eos=9)
prompt = (1, 2, 3, 4, 1)
continuation = (2, 3, 4, 1, 2, 3, 9)
lookup = PromptLookupDrafter(**config)
for depth, drafter in [(0, None), (2, lookup), (4, lookup)]:
    result = replay(prompt, continuation, depth=depth, drafter=drafter,
                    max_new_tokens=16, **config)
    print(depth, result.summary())
```

This example is synthetic. For a real comparison, record target and drafter
revisions, tokenizer identity, prompt/category, exact decoding settings,
context limit, EOS ID, generation budget and committed token IDs. Run each
strategy on the same recorded trace. Pass a separately loaded `GreedyDrafter`
from `speculative.ov_drafter` for CPU/NPU only after model compatibility checks.
Keep raw block records; aggregate counts before dividing, and report code,
math and prose separately. Conditional position acceptance uses only blocks
that actually reach that position; discarded proposals include unexamined tails.

Replay estimates greedy acceptance and logical verification block counts only.
It neither executes nor times the target, establishes batched numerical
agreement, measures memory traffic, nor proves physical NPU execution. Actual
runtime verification, latency per emitted token (not per block), and shared
DRAM measurements remain separate experiments. OpenVINO notes that near-tied
greedy tokens can differ with batched arithmetic; compare real outputs against
sequential decoding before making correctness or speed claims.

Reference: https://openvinotoolkit.github.io/openvino.genai/docs/concepts/optimization-techniques/speculative-decoding/

Run: `python -m unittest discover -s tests -p test_replay.py -v`.
