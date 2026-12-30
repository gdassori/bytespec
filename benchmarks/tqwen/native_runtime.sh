#!/usr/bin/env bash
# Rebuild the historical port for the pinned runtime, using target-specific ISA flags.
set -euo pipefail
readonly revision=7e927804233956317cd350fb9cc5d4f6e2ee5cb4
here="$(cd "$(dirname "$0")" && pwd)"
root="${1:?Expected a new build directory}"
mkdir "$root"
root="$(realpath "$root")"
src="$root/runtime"
git init -q "$src"
git -C "$src" fetch -q --no-tags --depth 1 https://github.com/TernaryNet/llama.cpp.git "$revision"
git -C "$src" checkout -q --detach FETCH_HEAD
[[ "$(git -C "$src" rev-parse HEAD)" == "$revision" ]]
patch="$here/../legacy/qwen4-ternary/vkspike/ternarynet-llamacpp-vulkan.patch"
git -C "$src" apply --check "$patch"
git -C "$src" apply "$patch"
mkdir "$root/bin"
for mode in cpu vulkan; do
    vk=OFF
    if [[ "$mode" == vulkan ]]; then vk=ON; fi
    # Hosted workers may have a different ISA. Explicit flags target the 255H
    # instead of inheriting the hosted runner's -march=native.
    cmake -S "$src" -B "$root/$mode" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON \
        -DGGML_AVX_VNNI=ON -DGGML_F16C=ON -DGGML_FMA=ON -DGGML_BMI2=ON \
        -DGGML_AVX512=OFF -DGGML_OPENMP=ON -DGGML_LLAMAFILE=ON \
        -DGGML_CUDA=OFF -DGGML_BLAS=OFF -DGGML_BACKEND_DL=OFF -DGGML_VULKAN="$vk" \
        -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
    cmake --build "$root/$mode" --target llama-bench --parallel 3
    install -m 755 "$root/$mode/bin/llama-bench" "$root/bin/llama-bench-$mode"
    grep -E '^GGML_(AVX_VNNI|OPENMP|LLAMAFILE|VULKAN|NATIVE):' "$root/$mode/CMakeCache.txt"
    # Do not execute a 255H-targeted binary on the hosted builder.
    ldd "$root/bin/llama-bench-$mode"
done
sha256sum "$root/bin/"*
