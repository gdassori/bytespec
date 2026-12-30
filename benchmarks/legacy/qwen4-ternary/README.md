# T-Qwen4-35B-A3B on CPU, and Vulkan ternary kernel experiments

Exploratory benchmarking and notes, not a maintained tool. Everything here was done
on one laptop (Intel Arc integrated GPU) and the numbers are specific to it.

The model used is TernaryNet's **T-Qwen4-35B-A3B** (ternary MoE), the ~9.8GB quantized
variant (not the 8.9GB one). It is run with the TernaryNet fork of llama.cpp,
branch `qwen4`: <https://github.com/TernaryNet/llama.cpp>. Neither the fork nor the
weights are vendored here and no redistribution rights are claimed over them.

## History and results

On 2026-12-25 the model was set up and run fully on CPU, using the fork built in an
offline Docker image.

- **CPU decode**: ~13 tok/s at 4-6 threads, 12 tok/s at 8, 7.6 tok/s at 10, 5.9 tok/s
  at 14. More threads hurt past the sweet spot.
- **No GPU backend**: the fork has ternary kernels for CPU, CUDA and Metal only (no
  Vulkan/SYCL), so the Arc iGPU was initially unused.
- **Vulkan spike** (`vkspike/`): a compute shader for the T3_2 ternary matvec only, built
  in an `ubuntu:26.04` container. It measured the iGPU at ~52-55 Gw/s versus CPU
  6 threads at ~27-55 Gw/s (noisy): about 1-2x, below the 2x goal, and the shader was
  not fully optimized. Container runs need `--group-add 991` (the render group on the
  test machine; adjust to yours).
- **Full Vulkan port**: kernels for all four ternary types were then written as an
  uncommitted diff against the fork (saved as
  `vkspike/ternarynet-llamacpp-vulkan.patch`, see below). `llama-bench`, 6 threads:

  | | decode CPU | decode GPU | pp512 CPU | pp512 GPU |
  |---|---|---|---|---|
  | ternary MoE | 13.2 tok/s | 15.8 tok/s | 108 tok/s | 121-150 tok/s |
  | dense Qwen3.6 Q4_K_M | 13.6 tok/s | 15.4 tok/s | 49 tok/s | 222 tok/s |

- **RAM mystery, root-caused**: an apparent ~24 GiB RAM saving on the iGPU path was
  initially unexplained. With the Vulkan iGPU backend, llama.cpp's `--load-mode auto`
  disables mmap and loads the whole ~21.8GB weight table into anonymous RAM (10GB RSS +
  11.7GB swap observed). Passing `-lm mmap` explicitly (now in `scripts/serve.sh` and
  `scripts/tq-gpu.sh`) gives ~1.1GB anonymous RAM, 0 swap, ~11-12GB in shared GPU memory.
- **Recommendation at the time**: for daily use on this laptop, a dense Q4_K_M model of
  comparable size is the practical choice. The ternary kernels are an interesting
  direction but did not yet beat a well-optimized Q4 baseline on this hardware.
- **Tool calling**: `opencode` was wired to the locally served model (below). It worked
  with the ternary model (one file-read tool-call task took ~2m48s); the Q4 path was
  not tested this way.

## Layout

```
scripts/    orchestration scripts (Docker, offline) + opencode.json
results/    build and run logs (tq-cmake.log, tq-ninja.log, tq-run.log)
vkspike/    Vulkan compute spike, benchmark scripts, raw logs (vkspike/results/),
            and the Vulkan patch for the llama.cpp fork
```

### scripts/

All run llama.cpp binaries inside offline containers (`--network none`).

- `tq.sh`: CPU run of the ternary model, interactive chat by default, or pass extra
  `llama-completion` args. Uses image `tq-build` and build dir `tq-build/`.
- `tq-gpu.sh`: same on the Vulkan iGPU (image `tq-vk-build`, build dir `tq-build-vk/`,
  `-ngl 99 -lm mmap`, serialized with `flock /tmp/tq-model.lock`). `tq-gpu-norea.sh` is
  the same without `--reasoning off`.
- `build-vk.sh`: offline CMake/Ninja Vulkan build of the fork sources (`tlc/`) into
  `tq-build-vk/` (targets: `llama-completion llama-bench test-backend-ops` by default).
- `run-vk.sh`: run any binary from the Vulkan build dir with the iGPU.
- `serve.sh [ternary|q4] [ngl]`: `llama-server` with `--jinja` (tool calls) on a unix
  socket; `proxy.py` exposes it on `127.0.0.1:8080` (OpenAI-compatible, `/v1`). The `q4`
  mode expects `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` in `~/.cache/carbon-llm/models`.
- `proxy.py`: tiny asyncio TCP-to-unix-socket forwarder (localhost only).
- `opencode.json`: opencode config using that server as a local OpenAI-compatible
  provider (`sk-local` is a placeholder key).

### vkspike/

- `t32.comp`: Vulkan compute shader, T3_2 ternary matvec. `spike.cpp`: host harness that
  runs it against the ggml CPU backend. `run.sh`: inside the container, compiles the
  shader with `glslc`, builds `spike` and sweeps `GROUP` and matrix shapes.
- `Dockerfile` (`ubuntu:26.04` + g++, Vulkan dev, glslc, Mesa drivers; tag `tq-vk`) and
  `Dockerfile.build` (adds cmake, ninja; tag `tq-vk-build`).
- `bench.sh <cpu|gpu> <threads> [args]`: offline `llama-bench`. `comp.sh <cpu|gpu>
  <threads> [n]`: greedy `llama-completion` timing. `q4cmp.sh`: ternary vs Q4 `llama-bench`
  on CPU and Vulkan, with peak extra RAM sampling. `final.sh`: serial CPU/GPU measurement
  run. `forkmm.cpp` / `forkmm.sh`: standalone test/bench of the fork-mul-mat Vulkan path.
- `results/`: raw logs from those runs. Compiled artifacts (`spike`, `t32.spv`) are not
  committed; `run.sh` regenerates them.
- `ternarynet-llamacpp-vulkan.patch`: the Vulkan changes made on top of the fork
  (modified `ggml-vulkan` sources plus new `fork_*.comp` shaders), generated with
  `git diff` after marking untracked files intent-to-add. It was developed against the
  `qwen4` branch checkout at the time and has not been rebased or validated against later
  commits.

## Reproducing

The scripts assume a working directory layout that is not committed. Under `scripts/`
(or adjust the paths) you need:

1. `tlc/`: clone of <https://github.com/TernaryNet/llama.cpp>, branch `qwen4`; optionally
   apply `vkspike/ternarynet-llamacpp-vulkan.patch` for Vulkan.
2. Docker images: `docker build -t tq-vk -f vkspike/Dockerfile vkspike`, then
   `docker build -t tq-vk-build -f vkspike/Dockerfile.build vkspike`. A CPU-only
   `tq-build` image/build dir is also referenced by `tq.sh`; its Dockerfile is not
   included (a plain toolchain image with cmake/ninja is enough).
3. Build: `scripts/build-vk.sh` (Vulkan); the CPU build in `tq-build/` was done the same
   way without `-DGGML_VULKAN=ON` (see `results/tq-cmake.log`).
4. Weights: download the T-Qwen4-35B-A3B 9.8GB GGUF files (two parts) into
   `models/t-qwen4/` (relative to the parent of `scripts/`), following TernaryNet's
   instructions and license.
5. Run `scripts/tq.sh` (CPU chat) or `scripts/tq-gpu.sh` (Vulkan); `scripts/serve.sh` for
   the local server. The `vkspike/*.sh` scripts use `vendor/tq-build*` and `models/t-qwen4`
   relative to the repo root parent layout used originally; edit the `P=`/`V=` variables
   at the top of each script to match your tree.
