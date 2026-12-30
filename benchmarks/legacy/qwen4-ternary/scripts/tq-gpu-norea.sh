#!/bin/bash
# offline iGPU (Vulkan) run of the ternary model: ./tq-gpu.sh            -> interactive chat
#                                                 ./tq-gpu.sh <args...>  -> extra llama-completion args
V=$(cd "$(dirname "$0")" && pwd); M=$V/../../models/t-qwen4
t=-i; [ -t 0 ] && t=-it
# the lock keeps one model in RAM at a time
exec flock /tmp/tq-model.lock docker run --rm $t --init --network none --device /dev/dri --group-add 991 --user $(id -u):$(id -g) -e HOME=/tmp \
  -v "$V/tq-build-vk:/v/tq-build-vk:ro" -v "$M:/m:ro" tq-vk-build \
  /v/tq-build-vk/bin/llama-completion --reasoning off -m /m/T-Qwen4-35B-A3B-9.8GB-00001-of-00002.gguf --ple /m/T-Qwen4-35B-A3B-9.8GB-00002-of-00002.gguf \
  -ngl 99 -lm mmap -ot per_layer_token_embd=CPU -t 6 -c 16384 --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 "${@:--cnv}"
