#!/usr/bin/env bash
# Build the pinned, CPU-only TernaryNet runtime on a disposable hosted worker.
set -euo pipefail
readonly revision=7e927804233956317cd350fb9cc5d4f6e2ee5cb4
root="${1:?Expected an empty build directory}"
mkdir -p "$root"
root="$(realpath "$root")"
src="$root/runtime"
mkdir "$src"
git -C "$src" init -q
git -C "$src" fetch -q --no-tags --depth 1 https://github.com/TernaryNet/llama.cpp.git "$revision"
git -C "$src" checkout -q --detach FETCH_HEAD
[[ "$(git -C "$src" rev-parse HEAD)" == "$revision" ]]
echo "Runtime revision $revision"
cd "$src"
sha256sum include/llama.h ggml/include/ggml.h ggml/src/ggml-cpu/ggml-cpu.c
# Record the public entry points needed by the single-token profiling driver.
grep -inE 'ple_|_ple|per_layer|extra_model|extra_file|split_path|override|additional|extra_tensor' include/llama.h
grep -inE 'ple_path|path_ple|ple_file|model_ple|ple_model|per_layer_token_embd' common/{arg,common}.cpp src/llama-model-loader.cpp || true
grep -nE 'ggml_compute_forward\(|(T3_2|P5_1|U27_1|U81_1)|MUL_MAT_ID' ggml/src/ggml-cpu/ggml-cpu.c
grep -nE 'T3_2|P5_1|U27_1|U81_1|MUL_MAT_ID' ggml/include/ggml.h
grep -riEn 'T3_2|P5_1|tiered|mixed.expert' src/models/*qwen* src/llama-{graph,model}.cpp | head -80 || true
cmake -S . -B "$root/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG" \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON \
  -DGGML_F16C=ON -DGGML_FMA=ON -DGGML_AVX512=OFF -DGGML_OPENMP=OFF \
  -DGGML_CUDA=OFF -DGGML_BLAS=OFF -DGGML_BACKEND_DL=OFF -DGGML_LLAMAFILE=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
cmake --build "$root/build" --target llama --parallel 3
