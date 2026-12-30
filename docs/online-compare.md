# Matched real-export greedy parity (GUI-161)

Use this correctness control before physical performance measurement. It
compares the target-only K=0 path to K=1 with an independent GenAI drafter,
using fresh target requests and the same pretokenized input. Target inference
recomputes full prefixes, including rollback; its wall durations are **not**
a KV-cache baseline or an accelerator speedup measurement.

Prepare trusted, immutable local exports. The target must be a causal
non-stateful, no-past IR with one logits output and int64 input_ids, optionally
int64 attention_mask and position_ids. The draft must be an OpenVINO GenAI
export compatible with its requested CPU or NPU. Use the same tokenizer.json
bytes and token ID semantics across both. No model is downloaded by this
command. A candidate small dense control pair is Qwen2.5-0.5B-Instruct (draft)
and Qwen2.5-1.5B-Instruct (target), but export signatures, actual tokenizer
identity and NPU support must be verified; the pair has not yet been tested.

See the [Optimum Intel export guide](https://huggingface.co/docs/optimum-intel/openvino/export)
for no-past text-generation export options. Do not use a stateful or
external-KV graph with this reference adapter.

Prepare a JSON array of token IDs using the pinned tokenizer, excluding a
terminal EOS and leaving at least two context positions. Confirm vocabulary
width, context limit and EOS against the loaded model. Pin the two export
directory identities with `python -m speculative.export_identity DIRECTORY`, using trusted
previously recorded fingerprints for subsequent comparisons.

```bash
python -m speculative.online_compare \
  --target target-export --target-sha256 TARGET_SHA256 \
  --draft draft-export --draft-sha256 DRAFT_SHA256 \
  --target-device CPU --draft-device CPU \
  --prompt prompt.json --vocab-size VOCAB_SIZE --context-limit CONTEXT_LIMIT \
  --eos EOS_ID --max-new-tokens 16
```

Start CPU/CPU. On the authorized private hardware controller, separately
validate CPU/NPU or GPU/NPU if the exact pinned exports and device runtime
support those paths. The current controller does not yet have this workload
admitted; do not launch it through another runner or bypass its existing
preflight. Device inventory and request labels do not prove physical
execution. The report explicitly sets execution_verified=false.

A successful run reports identical emitted tokens, termination and final
target logits within the stated tolerance. The CLI reserves at least two positions for a positive K=1 proposal. For
other callers of the comparison function, proposal_exercised=false is not
evidence of speculative verification. Export hashes are checked before
loading and after the comparison; directories must remain immutable. The
caller must independently validate causal masking, special-token semantics,
runtime settings and model provenance. Results are not comparable to native
Qwen4 ternary CPU/Vulkan throughput.


For an explicitly paired depth sweep, add `--depths 1 2 4 8 --repeats 2`.
Each requested K gets a fresh K=0 control in every repeat; the next round
reverses both depth order and within-pair execution order. The sweep retains
all per-pair generation durations, emitted tokens, proposal/acceptance counts
and parity outcomes rather than collapsing unequal workloads into one ratio.
Target-only token output must also agree across pairs. Requested K can be
clipped by context, EOS or remaining output budget; inspect proposal counts.
The default command retains the original single K=0/K=1 report. Sweeps are
bounded to eight unique positive depths and ten repeats, and are still
full-prefix correctness controls, not hardware-qualified performance evidence.
