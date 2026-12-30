# ByteSpec native runtime

This directory is the standalone C++20/Linux runtime, not a llama.cpp or GGML
wrapper. The historical benchmark adapters live outside this runtime. This
first increment implements read-only mapped tensors and GGUF directory
inspection, not inference.

```sh
make -C runtime -j2 test
runtime/build/bytespec-inspect /path/to/model.gguf
```

The loader checks bounded GGUF v3 metadata and directory lengths, exact storage
geometry (including the pinned Qwen4 custom quant layouts), overflow,
alignment, duplicate names, and non-overlapping tensor ranges. It does not
decode tensors, authenticate model files, interpret tokenizer metadata, merge
GGUF shards or claim support for every listed format. Callers must verify the
checkpoint fingerprint and keep the underlying regular file immutable while
mapped. The mapping is read-only, no accelerator APIs are invoked, and model
payloads are not eagerly read during directory parsing. Tensor spans are valid
only while their owning ModelFile is alive.

Next: scalar F32/Q8_0 and custom ternary row operations, then independently
dispatched AVX2/AVX-VNNI kernels, model execution, Vulkan and OpenVINO graph
integration. The pinned external reference remains an offline oracle only.
