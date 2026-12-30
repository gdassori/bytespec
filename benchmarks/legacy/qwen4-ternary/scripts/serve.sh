#!/bin/bash
# OpenAI-compatible server with tool calls on http://127.0.0.1:8080/v1   usage: ./serve.sh [ternary|q4] [ngl]
# The server runs without network and listens on a unix socket; proxy.py exposes it on localhost only.
V=$(cd "$(dirname "$0")" && pwd)
case ${1:-ternary} in
  ternary) M="-m /t/T-Qwen4-35B-A3B-9.8GB-00001-of-00002.gguf --ple /t/T-Qwen4-35B-A3B-9.8GB-00002-of-00002.gguf -ot per_layer_token_embd=CPU";;
  q4) M="-m /q/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf";;
  *) echo "usage: $0 [ternary|q4] [ngl]" >&2; exit 2;;
esac
rm -f "$V/sock/llama.sock"
python3 "$V/proxy.py" "$V/sock/llama.sock" & P=$!
trap 'kill $P; docker stop tq-server >/dev/null 2>&1' EXIT
flock /tmp/tq-model.lock docker run --rm --init --name tq-server --network none --device /dev/dri --group-add 991 --user $(id -u):$(id -g) -e HOME=/tmp \
  -v "$V/tq-build-vk:/v/tq-build-vk:ro" -v "$V/../../models/t-qwen4:/t:ro" -v "$HOME/.cache/carbon-llm/models:/q:ro" -v "$V/sock:/s" tq-vk-build \
  /v/tq-build-vk/bin/llama-server $M -lm mmap -a local --host /s/llama.sock -ngl ${2:-99} -t 6 -c 32768 -np 1 --jinja
