# ByteSpec

ByteSpec runs T-Qwen4-35B-A3B on the integrated Intel GPU of a Core Ultra 7
255H under Linux. The current work targets direct GPU execution with Level
Zero and SIMD16 Intel vISA assembly for the packed ternary projections.
Intel's offline compiler lowers the inline assembly and the remaining device
code to a native ARL-H B0 image. The host launcher is C11.

[Benchmark report](https://gdassori.github.io/bytespec/) ·
[GPU implementation and measurement protocol](runtime/intel/README.md) ·
[Research roadmap and issues](https://linear.app/rangos/project/bytespec-db4bf34e79db/overview)

The active benchmark runs the full greedy target on the iGPU. The NPU and
OpenVINO experiments remain as historical controls. Neither is required by
the GPU benchmark. Earlier CPU and Vulkan results are useful for comparison
only when the checkpoint, input, output sequence and precision agree.

## M0 — Memory baseline

Start with the CPU streaming control. Requires Linux, Python 3.10+ and a
C++20 compiler such as GCC.

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/run_memory.py --sizes 256,1024 --threads 1,2,4,8,16 \
    --repeat 7 --output results/cpu.jsonl --note "AC power; otherwise idle"
```

The runner produces raw JSONL samples and summaries. It measures **logical
streaming throughput**, not hardware DRAM traffic. GPU inference is measured separately on the physical laptop.
See [benchmark protocol](docs/benchmark-protocol.md).

All performance claims require reproducible measurements.
