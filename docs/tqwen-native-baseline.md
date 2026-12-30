# Recovered T-Qwen4 CPU / Vulkan work (GUI-225)

The historical [qwen4-ternary experiment](https://github.com/gdassori/ternary-kernels/tree/d824c87d7f8bad9385db01acf0a6826481abe6f7/qwen4-ternary)
is preserved byte-for-byte under `benchmarks/legacy/qwen4-ternary/`. It includes
the four-format Vulkan patch, shader spike, scripts, and historical logs. Those
scripts are archived, not executed on the dedicated runner; in particular, do
not reuse their historical Docker/group assumptions.

The old logs measured 13.60 tok/s CPU and 15.64 tok/s Vulkan (tg64, six threads),
and 107.96 / 124.26 tok/s pp512. They are historical evidence, not new ByteSpec
measurements. The new runtime is pinned to 7e927804233956317cd350fb9cc5d4f6e2ee5cb4.
All four modified source preimages have matching Git blob IDs on this revision;
the build first checks patch application. The four new shader files are included.
The port still requires a new build and physical execution validation.

## Reproduction

The [workflow](../.github/workflows/tqwen-native.yml) uses a disposable hosted Ubuntu 26.04 container (matching the historical
shader compiler distribution) with explicit 255H-compatible AVX2/AVX-VNNI, BMI2, FMA and F16C flags,
Release, OpenMP and llamafile. This is not a literal `-march=native` build:
the hosted CPU is not a 255H. CPU-only and Vulkan builds use the same pinned
source and flags aside from the backend. The original script's `-lm mmap`
avoids anonymous loading of the large per-layer table.

After review and successful hosted build on public master, approve the exact
source revision and artifact receipt in the private `gdassori/bytespec-bench`
controller (GUI-226). The public workflow never dispatches the ThinkPad.
The private hardware job is serialized with existing ThinkPad jobs and requires the
dedicated non-root runner, verified binary digests, the two pinned cached
weights, six available CPUs, Intel Vulkan device, AC, memory headroom, and
the versioned native thermal policy. No Docker or privilege changes.
At the owner’s request the native ABBA schema v2 removes the application
legacy 80/95°C thresholds, while retaining AC admission, readable temperature
telemetry, fixed cooldowns, bounded command timeouts, and a fail-safe at the
[manufacturer-specified 255H maximum operating temperature](https://www.intel.com/content/www/us/en/products/sku/241751/intel-core-ultra-7-processor-255h-24m-cache-up-to-5-10-ghz/specifications.html)
of 110°C. This policy does not guarantee a lack of throttling. Hardware and
firmware thermal throttling/shutdown settings are not modified.
All other benchmark protocols retain their original software thresholds.
Report schema v1 remains the guarded historical protocol; do not pool
or silently compare thermally different sessions as matched evidence.
Run CPU/Vulkan/Vulkan/CPU (each six threads, pp64/pp512/tg64, three repetitions).
Cool 90 seconds before each invocation. Preserve stdout, stderr, samples,
condition observations and revision metadata. Incomplete sessions do not
produce a qualified summary. GPU layer placement is checked against verbose
runtime logs in addition to the explicit selected device; this alone is not
a numerical GPU parity test.

## Gates after the initial recovery

- Resolve any build and shader compatibility issues on hosted CI, then
  run numerical backend tests and compare greedy outputs on the actual iGPU.
- Compare new stock six-thread rates against the historical logs; record any
  difference in compiler, flags, runtime, model pins, affinity and temperatures.
- Keep the existing one-worker U27 cache experiment separate until its
  global mutable state is redesigned and tested for concurrent workers.
  Neither new benchmark variant uses that cache. Compare the multithreaded
  optimized path only after exactness and lifetime testing.
- Retain original archived results and new raw artifacts in Linear. Never
  extrapolate one-core gains to six threads or Vulkan.
