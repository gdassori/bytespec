#!/bin/bash
# offline Vulkan build of the fork sources in scripts/tlc into scripts/tq-build-vk
V=$(cd "$(dirname "$0")" && pwd); mkdir -p "$V/tq-build-vk"
exec docker run --rm --network none --user $(id -u):$(id -g) -e HOME=/tmp -v "$V/tlc:/src:ro" -v "$V/tq-build-vk:/v/tq-build-vk" tq-vk-build sh -c '
  [ -f /v/tq-build-vk/build.ninja ] || cmake -S /src -B /v/tq-build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON
  ninja -C /v/tq-build-vk '"${*:-llama-completion llama-bench test-backend-ops}"
