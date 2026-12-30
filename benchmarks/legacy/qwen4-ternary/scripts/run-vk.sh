#!/bin/bash
# run a binary of the Vulkan build offline with the iGPU: ./run-vk.sh <binary> [args...]
V=$(cd "$(dirname "$0")" && pwd)
exec flock /tmp/tq-model.lock docker run --rm --init --network none --device /dev/dri --group-add 991 --user $(id -u):$(id -g) -e HOME=/tmp \
  -v "$V/tq-build-vk:/v/tq-build-vk:ro" -v "$V/../../models/t-qwen4:/m:ro" tq-vk-build /v/tq-build-vk/bin/"$@"
