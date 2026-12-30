# ByteSpec native runtime

This directory is the standalone C++20/Linux runtime, not a llama.cpp or GGML
wrapper. The historical benchmark adapters live outside this runtime. This
runtime implements read-only mapped tensors, GGUF directory inspection, and
first-party scalar and AVX2 ternary row operations, not full-model inference.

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

The row APIs in `quant.hpp` implement F32, Q8_0, T3_1/T3_2/T3_3 and
U27_1/U81_1 scalar decoded-weight operations. The hand-written SysV x86-64
AVX2 T3 kernel uses packed byte shuffles, sign-selects FP32 activations, and
reduces in FP64 before scaling each group; no dense weight expansion or
unverified ISA use. Other architectures and formats retain the scalar path.
A parallel sum can differ slightly from sequential FP64 accumulation; this
is not yet full-model logit or token parity. No performance claim is made
until measuring comparable workloads on the target hardware.

Next: fused ternary expert matvec, AVX-VNNI experiments, native Qwen4 graph/state,
Vulkan and OpenVINO graph integration. The pinned external reference remains an offline oracle only.

## Kernel-only benchmark

The `bytespec-kernel-bench` target runs six-worker scalar or AVX2 matrix-vector
projections on a bounded contiguous slice of a real GGUF T3 tensor. It warms
once, repeats five times, and records raw wall timings including worker startup.
The private controller verifies the exact core and binary, supplies AC/thermal
guards, and runs scalar/AVX2/AVX2/scalar with numerical output parity. This
measures logical packed bytes/s and rows/s with a deterministic activation;
the tensor subset may fit in cache. It is not a full model, an expert routing
workload, physical DRAM bandwidth or generated token throughput. Do not use
the synthetic fixture test as hardware evidence.
