#!/bin/bash
# offline greedy llama-completion timing: ./comp.sh <cpu|gpu> <threads> [n] [docker -e args...]
P=$(cd "$(dirname "$0")/.." && pwd); w=$1; t=$2; n=${3:-40}; shift; shift; shift
if [ $w = gpu ]; then B=tq-build-vk; I=tq-vk-build; ngl=99; else B=tq-build; I=tq-build; ngl=0; fi
exec flock /tmp/tq-model.lock docker run --rm --init --network none --device /dev/dri --group-add 991 --user $(id -u):$(id -g) -e HOME=/tmp "$@" -v $P/scripts/$B:/v/$B:ro -v $P/../models/t-qwen4:/m:ro $I \
  /v/$B/bin/llama-completion -m /m/T-Qwen4-35B-A3B-9.8GB-00001-of-00002.gguf --ple /m/T-Qwen4-35B-A3B-9.8GB-00002-of-00002.gguf -ngl $ngl -t $t -c 4096 \
  -p "The capital of France is Paris. The capital of Italy is" -n $n --temp 0 -no-cnv < /dev/null 2>&1
