#!/bin/bash
# offline llama-bench, ternary vs Q4, CPU and Vulkan, one at a time
P=$(cd "$(dirname "$0")/.." && pwd)
T="-m /t/T-Qwen4-35B-A3B-9.8GB-00001-of-00002.gguf --ple /t/T-Qwen4-35B-A3B-9.8GB-00002-of-00002.gguf"
Q="-m /q/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
for m in "$T" "$Q"; do for w in cpu gpu; do
  if [ $w = gpu ]; then B=tq-build-vk; I=tq-vk-build; ngl=99; else B=tq-build; I=tq-build; ngl=0; fi
  echo "== $w $m"; a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  ( min=$a; trap 'echo "peak extra RAM: $(( (a-min)/1048576 )) GiB"; exit' TERM
    while :; do v=$(awk '/MemAvailable/{print $2}' /proc/meminfo); [ $v -lt $min ] && min=$v; sleep 2; done ) & mon=$!
  flock /tmp/tq-model.lock timeout 900 docker run --rm --init --network none --device /dev/dri --group-add 991 --user $(id -u):$(id -g) -e HOME=/tmp \
    -v $P/scripts/$B:/v/$B:ro -v $P/../models/t-qwen4:/t:ro -v $HOME/.cache/carbon-llm/models:/q:ro $I \
    /v/$B/bin/llama-bench $m -ngl $ngl -t 6 -p 512 -n 64 -r 3 2>&1 | grep -E '^\| |rror|fail' 
  kill $mon; wait $mon
done; done
