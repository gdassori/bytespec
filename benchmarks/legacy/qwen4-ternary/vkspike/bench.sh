#!/bin/bash
# offline llama-bench: ./bench.sh <cpu|gpu> <threads> [llama-bench args]
P=$(cd "$(dirname "$0")/.." && pwd); w=$1; t=$2; shift 2
if [ $w = gpu ]; then B=tq-build-vk; I=tq-vk-build; ngl=99; else B=tq-build; I=tq-build; ngl=0; fi
exec flock /tmp/tq-model.lock docker run --rm --init --network none --device /dev/dri --group-add 991 --user $(id -u):$(id -g) -e HOME=/tmp -v $P/scripts/$B:/v/$B:ro -v $P/../models/t-qwen4:/m:ro $I \
  /v/$B/bin/llama-bench -m /m/T-Qwen4-35B-A3B-9.8GB-00001-of-00002.gguf --ple /m/T-Qwen4-35B-A3B-9.8GB-00002-of-00002.gguf -ngl $ngl -t $t "$@" 2>&1
