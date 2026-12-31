# ByteSpec native runtime

The standalone Linux runtime has C++20 backends for Vulkan compute and x86-64 AVX2.
It reads the pinned Qwen4 text pair and runs a bounded greedy target without
linking llama.cpp or GGML. The external baseline remains separate.

```sh
make -C runtime -j2 test
runtime/build/bytespec-inspect /path/to/model.gguf
```

The loader checks bounded GGUF v3 metadata and directory lengths, exact storage
geometry (including the pinned Qwen4 custom quant layouts), overflow,
alignment, duplicate names, and non-overlapping tensor ranges. The loader does not
decode tensors, authenticate model files, interpret tokenizer metadata, merge
GGUF shards or claim support for every listed format. Callers must verify the
checkpoint fingerprint and keep the underlying regular file immutable while
mapped. The mapping is read-only, no accelerator APIs are invoked, and model
payloads are not eagerly read during directory parsing. Tensor spans are valid
only while their owning ModelFile is alive.

The row APIs in `quant.hpp` implement F32, F16, BF16, P5_1, Q8_0, T3_1/T3_2/T3_3 and
U27_1/U81_1 scalar decoded-weight operations. The x86-64 assembly kernels decode packed
T3, P5, U27 and U81 weights into vector registers. Single and paired paths
use the same FP64 accumulation order. A pair shares weight loads and unpacking
across two activations. Dispatch requires AVX2, FMA and F16C. Other CPUs and
formats retain the scalar kernels. The accelerator benchmark requires a
supported x86-64 host.

## Native Vulkan target

Install a Vulkan 1.1 loader, development headers, glslang, SPIR-V tools and
a compute ICD. Use a separate build directory for the accelerated binary.

```sh
make -C runtime -j2 VULKAN=1 BUILD=build/vk build/vk/bytespec-kernel-bench vulkan-test
```

The build validates and embeds the shader modules. Fixtures permit a software
ICD. The production command `bytespec-kernel-bench CORE --vulkan-verify TABLE`
requires an Intel integrated GPU. It uses the same paired wire format for
both benchmark arms, with a sentinel proposal for single steps.

Two reusable command buffers evaluate all 40 target blocks, routed experts,
signed activation transforms, recurrent memory, causal attention and both
vocabulary shards. The CPU gathers the sparse input rows from the mapped
GGUF files, checks the final tile winners and advances the committed cursor.
The large PLE table stays file-backed. Each round uses one queue submission
and one fence. The GPU keeps the packed target matrices and FP32 state in
coherent shared memory. Recurrent layers rotate three memory slots. Cache
and convolution writes for a rejected proposal are overwritten on the next
round. Both paths preserve the residual before the output HC mixer.

The benchmark uses the trained NextN block on OpenVINO NPU. Only its draft
head is restricted to the 40,960 high-tier physical rows, mapped back to
logical IDs. The verifier always considers all 248,320 IDs. The supervisor
requires identical greedy outputs between the two Vulkan arms, checks
device evidence and records whether the sequence matches the historical
CPU control. A threshold comparison against the earlier FP16 KV benchmark
does not imply the same workload or an MTP speedup. Use the matched Vulkan
control for the latter.

## Short text decode

The private controller verifies the binary and both immutable files before
starting the supervised decode worker. One invocation of the standalone
binary consumes up to 65 little-endian uint32 token IDs. Each reply contains
the greedy uint32 ID followed by four lanes of 2048 FP32 residuals before the
final HC mixer. A new process starts each sequence. Only the trusted second
shard may lack architecture metadata.

Both arms exclude the same single document boundary step. The first arm
measures the Vulkan target alone. In the paired arm, block 40 on the NPU
proposes a token following the current token. The verifier consumes both
positions together. The first attention query sees only committed history
and its own key. On a greedy match it publishes both checkpoints and emits
the accepted token plus a bonus. On rejection it drops the speculative KV
row, PLE and recurrent checkpoint and emits only the correction. The final
unpaired position, when needed, uses a single target step. The host updates
the NPU prefix only with committed pairs of tokens and target residuals.

The verifier accepts two little-endian uint32 values per request. The second
is a proposal or UINT32_MAX for a single position. A match adds one bonus
reply immediately after the first frame. The benchmark compares both sequences
of exactly 64 greedy emissions, including any EOS tokens. The outer timer
includes draft, routing, transfers, corrections, prefix updates and verification.
Setup and warmup are outside the denominator. The guarded supervisor
validates the timing and replay evidence before accepting the measurement.

The target writes one bounded JSON profile on shutdown. Vulkan records
hardware IDs, resident weight bytes, submissions and dispatches. In the
six-thread CPU backend (`--decode` and `--verify`), layer, operation
and matrix wall-clock totals overlap. Compare each breakdown against total
target time separately. Packed byte counts describe logical reads of the
scheduled matrices, including uncommitted work, without estimating DRAM
traffic. For a synthetic projection comparison without a model, run

```sh
CXXFLAGS="-O3 -g0" make -C runtime build/projection-profile
runtime/build/projection-profile
```

Only short text prefixes are supported. The entire visible prefix fits the
QSA budget. Target K/V is FP32. Internal token parity does not establish
logit parity with the historical FP16-cache Vulkan benchmark.

## Kernel-only benchmark

The `bytespec-kernel-bench` target runs six-worker scalar or AVX2 matrix-vector
projections on a bounded contiguous slice of a real GGUF T3 tensor. It warms
once, repeats five times, and records raw wall timings including worker startup.
The private controller verifies the exact core and binary, checks AC and records CPU
temperature, and runs scalar/AVX2/AVX2/scalar with numerical output parity. This
measures logical packed bytes/s and rows/s with a deterministic activation;
the tensor subset may fit in cache. It is not a full model, an expert routing
workload, physical DRAM bandwidth or generated token throughput. Do not use
the synthetic fixture test as hardware evidence.
