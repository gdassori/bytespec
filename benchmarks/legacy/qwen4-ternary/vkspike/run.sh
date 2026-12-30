#!/bin/sh
# build and run inside the offline container:  /src = fork sources, /v/tq-build = built libs, /s = this folder
set -e
cd /s
glslc --target-env=vulkan1.3 -O t32.comp -o t32.spv
g++ -O2 -std=c++17 -I/src/ggml/include spike.cpp -L/v/tq-build/bin -lggml -lggml-base -lggml-cpu -lvulkan -Wl,-rpath,/v/tq-build/bin -o spike
for g in 1 8 16; do GROUP=$g ./spike 2048 512 960 6; GROUP=$g ./spike 512 2048 960 6; done
