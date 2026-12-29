# Matched full-prefix draft profiling (GUI-157)

This is a proposal-only benchmark, not an end-to-end speculative decoding
benchmark. Run using a local exported draft checkpoint and a version-1
sequential greedy trace manifest whose tokenizer and token-ID space match
the actual draft and target exports. Pin the source checkpoint revision,
export configuration and driver/runtime versions separately. For the 255H,
the OpenVINO 2026 NPU guide specifies symmetric 4-bit compression, group
size 128 for smaller models, and ratio 1.0; this is a candidate export
configuration, not proof of compatibility for any specific checkpoint.
See https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html.

```bash
python -m speculative.profile_drafter \
    --manifest traces/held-out.json --model draft-export \
    --model-revision YOUR_PINNED_CHECKPOINT_AND_EXPORT_ID \
    --target-tokenizer target-export/tokenizer.json \
    --devices CPU NPU --depths 1 2 4 8 --offsets 0 8 32 \
    --warmup 2 --repeats 10 --output results/draft-profile.json
```

The runner validates the manifest and tokenizer hash and rejects an absent
requested device before loading a model. The model revision is a caller
label, not an independently verified export fingerprint.
It clips requests to leave space for a correction or bonus, skips positions
with no remaining positive draft budget, and uses the same committed target
prefixes and seeded case order for each device. The device order is shuffled
once per run. It passes no uncommitted continuation to the drafter. Repeated
greedy proposals must match within each device; differences across devices
are retained as explicit parity results rather than hidden or retried.
Accepted-prefix counts are comparisons against the offline target trace,
not online verifier throughput.

Pipeline construction, first call at each case, and warm repeated calls
are reported separately. First call at a case is not necessarily a cold
runtime call. Full-prefix replay may benefit from implementation-specific
caching. Timing includes host orchestration and does not isolate prefill,
decode, compilation or device execution. Run independent processes and
multiple seeds under matched power/thermal conditions before drawing
performance conclusions.

The runtime device is an explicit request; inventory is not proof of actual
GenAI execution. The report always sets execution_verified=false. Obtain
separate runtime/device tracing before claiming NPU LLM execution. No physical
DRAM bytes, SRAM residency, energy or target speedup are established here.
Synthetic trace and fake-runtime tests are not physical accelerator evidence.
