#!/usr/bin/env bash
# Build the isolated comparison tool against the same fork and patch as GUI-225.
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
# Replace exactly one routine. Abort on changes to its signature or implementation.
python3 - "$src/tools/llama-bench/llama-bench.cpp" "$here/fixed_kv.cpp.inc" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys

source, replacement = map(Path, sys.argv[1:])
body = source.read_text()
start = body.index("static bool test_gen(")
end = body.index("\n}", start) + 2
if sha256(body[start:end].encode()).hexdigest() != "69ece7199d99aee105726759b8247c333f02e5312afd1740a1ffcde2f7551d48":
    raise ValueError("Unexpected llama-bench generation routine")
source.write_text(body[:start] + replacement.read_text() + body[end:])
PY
mkdir "$root/bin"
# Hosted workers may have a different ISA. Explicit flags target the 255H
# instead of inheriting the hosted runner's -march=native.
cmake -S "$src" -B "$root/vulkan" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON \
    -DGGML_AVX_VNNI=ON -DGGML_F16C=ON -DGGML_FMA=ON -DGGML_BMI2=ON \
    -DGGML_AVX512=OFF -DGGML_OPENMP=ON -DGGML_LLAMAFILE=ON \
    -DGGML_CUDA=OFF -DGGML_BLAS=OFF -DGGML_BACKEND_DL=OFF -DGGML_VULKAN=ON \
    -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
cmake --build "$root/vulkan" --target llama-bench --parallel 4
install -m 755 "$root/vulkan/bin/llama-bench" "$root/bin/llama-kv-vulkan"
grep -E '^GGML_(AVX_VNNI|OPENMP|LLAMAFILE|VULKAN|NATIVE):' "$root/vulkan/CMakeCache.txt"
# Do not execute a 255H-targeted binary on the hosted builder.
ldd "$root/bin/llama-kv-vulkan"
