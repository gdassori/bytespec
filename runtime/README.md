# ByteSpec native runtime

The standalone Linux runtime uses C++20 and a SysV x86-64 AVX2 kernel.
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
U27_1/U81_1 scalar decoded-weight operations. The hand-written SysV x86-64
AVX2 T3 kernel uses packed byte shuffles, sign-selects FP32 activations, and
reduces in FP64 before scaling each group; no dense weight expansion or
unverified ISA use. Other architectures and formats retain the scalar path.
A parallel sum can differ slightly from sequential FP64 accumulation; this
is not yet full-model logit or token parity. No performance claim is made
until measuring comparable workloads on the target hardware.

## Short text decode

The private controller verifies the binary and both immutable files before
starting the supervised decode worker. One invocation of the standalone
binary consumes up to 65 little-endian uint32 token IDs. Each reply contains
the greedy uint32 ID followed by four lanes of 2048 FP32 residuals before the
final HC mixer. A new process starts each sequence. Only the trusted second
shard may lack architecture metadata.

Both arms start with the same document boundary and exclude the first target
step. The first arm measures the six-thread CPU target. The second uses the
trained block 40 on OpenVINO NPU to propose each next token, then verifies it
with that same CPU target. This serial depth-one control measures all draft,
host selection, transfer, correction and target costs. It gives no batched
verification speedup. Each timed sequence contains exactly 64 greedy emissions
even if EOS occurs. The supervisor checks identical token IDs. The host
selects experts and tokens and maintains the cache. Compilation and model
setup are recorded separately.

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
