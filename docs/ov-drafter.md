# GUI-157: Greedy OpenVINO drafter

The initial adapter is a stateless, single-stream proposal API, not an accelerated verifier. It passes committed token IDs directly to a dedicated non-chat GenAI pipeline and reserves one context and generation slot for a target correction or bonus. The caller must enforce termination, discard proposals after rejection, and call again with the actual committed prefix. An empty proposal means use the target alone if budget remains.

Use an exported local draft model and the tokenizer.json from the actual target export. Byte-identical tokenizer files are a conservative gate; different serializations of equivalent tokenizers can be rejected. This is not proof of correct model/tokenizer binding. Verify both models' actual token ID space, vocabulary size (including padded IDs), special token IDs and context configuration separately. The current API supports one EOS ID and greedy decoding only. Unexpected short output without EOS is an explicit error, not evidence of a valid stop. The caller may disable drafting and continue on the target when the draft fails.

Example (requires compatible OpenVINO, OpenVINO GenAI and NumPy versions and an appropriate driver for NPU):

```python
from pathlib import Path
from speculative.ov_drafter import load_drafter

draft = load_drafter(
    Path("draft-export"), Path("target-export/tokenizer.json"),
    device="NPU", vocab_size=151936, context_limit=1024, eos=151645,
)
# Illustrative IDs and limits only: replace with the actual model configuration.
proposed = draft.propose([100, 200], depth=4, remaining=32)
```

The implementation requests an explicit CPU or NPU device, but this request is not independent hardware evidence. The GenAI runtime and physical NPU have not been tested here. A fresh full prefix is sent each call; no KV cache residency or incremental reuse is promised.

## Tests

```bash
python3 -m unittest discover -s tests -p 'test_ov_drafter.py' -v
python3 -m unittest discover -s tests -p 'test_reference.py' -v
```

Fake runtime tests validate encoded output, explicit device selection, EOS, malformed results, tokenizer gate, generation and context budget, and restart using the existing greedy oracle. These tests are not throughput measurements.

## Hardware gates

- Pin the actual model revision, export, driver and runtime versions; run the explicit accelerator probe and establish the actual GenAI execution device with runtime/device evidence.
- Compare CPU and NPU at matching prefixes and draft depths, including first invocation, repeated calls, accepted tokens, and end-to-end target verification time.
- Measure full-prefix replay overhead before implementing incremental state. Keep target-only and cheap prompt-lookup controls. A smaller draft does not imply a speedup on shared DRAM.
- An external Lunar Lake characterization reported a slowdown when combining a GPU target and NPU draft; do not transfer these results to Arrow Lake without measurement.

References:
- https://docs.openvino.ai/2025/api/genai_api/_autosummary/openvino_genai.LLMPipeline.html
- https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html
- https://github.com/openvinotoolkit/openvino/discussions/36484
