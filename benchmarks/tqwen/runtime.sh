#!/usr/bin/env bash
# Build the pinned, CPU-only TernaryNet runtime on a disposable hosted worker.
set -euo pipefail
readonly revision=7e927804233956317cd350fb9cc5d4f6e2ee5cb4
root="${1:?Expected an empty build directory}"
mkdir -p "$root"
root="$(realpath "$root")"
here="$(cd "$(dirname "$0")" && pwd)"
src="$root/runtime"
mkdir "$src"
git -C "$src" init -q
git -C "$src" fetch -q --no-tags --depth 1 https://github.com/TernaryNet/llama.cpp.git "$revision"
git -C "$src" checkout -q --detach FETCH_HEAD
[[ "$(git -C "$src" rev-parse HEAD)" == "$revision" ]]
echo "Runtime revision $revision"
cd "$src"
sha256sum include/llama.h ggml/include/ggml.h ggml/src/ggml-cpu/ggml-cpu.c
git grep -n -E 'fork_v32|fork_acc_fmadd|fork_acc_sum|fork_v16' -- ggml/src/ggml-cpu/arch/x86/ | sed -n '1,75p'
git grep -n -E 'fork_v32|fork_acc_fmadd|fork_acc_sum|fork_v16' -- 'ggml/src/*.h' 'ggml/src/*.inc' | sed -n '1,60p'
python3 -Es "$here/instrument.py" "$src"
cp "$here/driver.cpp" bytespec_driver.cpp
c++ -std=c++17 -Iinclude -Iggml/include -fsyntax-only bytespec_driver.cpp
cat >> CMakeLists.txt <<'CMAKE'

add_executable(bytespec-profile bytespec_driver.cpp)
target_compile_features(bytespec-profile PRIVATE cxx_std_17)
target_link_libraries(bytespec-profile PRIVATE llama)
CMAKE
cmake -S . -B "$root/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG" \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON \
  -DGGML_F16C=ON -DGGML_FMA=ON -DGGML_AVX512=OFF -DGGML_OPENMP=OFF \
  -DGGML_CUDA=OFF -DGGML_BLAS=OFF -DGGML_BACKEND_DL=OFF -DGGML_LLAMAFILE=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
cmake --build "$root/build" --target bytespec-profile --parallel 3
install -m 755 "$root/build/bin/bytespec-profile" "$root/bytespec-profile"
sha256sum "$root/bytespec-profile"
ldd "$root/bytespec-profile"
if "$root/bytespec-profile"; then
    echo "Expected missing inputs to fail"
    exit 1
else
    [[ "$?" == 2 ]]
fi
"$root/bytespec-profile" --check-u27
