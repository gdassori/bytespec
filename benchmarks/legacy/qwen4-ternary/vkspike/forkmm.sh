#!/bin/bash
# build and run forkmm.cpp against vendor/tq-build-vk, offline
S=$(cd "$(dirname "$0")" && pwd); V=$S/../scripts
exec flock /tmp/tq-model.lock docker run --rm --init --network none --device /dev/dri --group-add 991 --user $(id -u):$(id -g) -e HOME=/tmp -e REPS -e BENCH \
  -v "$V/tlc:/src:ro" -v "$V/tq-build-vk:/v/tq-build-vk:ro" -v "$S:/s:ro" tq-vk-build sh -c '
  B=/v/tq-build-vk/bin
  g++ -O2 -std=c++17 -I/src/ggml/include /s/forkmm.cpp -L$B -lggml -lggml-base -lggml-cpu -Wl,-rpath,$B -Wl,-rpath-link,$B -o /tmp/forkmm && /tmp/forkmm'
