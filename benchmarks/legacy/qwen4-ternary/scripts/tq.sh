#!/bin/bash
# offline CPU run of the ternary model: ./tq.sh            -> interactive chat
#                                       ./tq.sh <args...>  -> extra llama-completion args
V=$(cd "$(dirname "$0")" && pwd); M=$V/../../models/t-qwen4
t=-i; [ -t 0 ] && t=-it
exec docker run --rm $t --init --network none --user $(id -u):$(id -g) -v "$V/tq-build:/v/tq-build:ro" -v "$M:/m:ro" tq-build \
  /v/tq-build/bin/llama-completion -m /m/T-Qwen4-35B-A3B-9.8GB-00001-of-00002.gguf --ple /m/T-Qwen4-35B-A3B-9.8GB-00002-of-00002.gguf \
  -t 6 -c 16384 --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 "${@:--cnv}"
