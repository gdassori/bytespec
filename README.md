# ByteSpec

Bandwidth-aware speculative inference on shared-memory CPU/iGPU/NPU hardware.

This independent research project starts with a single-stream MoE target and
an Intel Core Ultra 7 255H laptop. It investigates whether speculative decoding
reduces total bytes per emitted token enough to justify drafter and
verification overhead. No dependency on Rang OS.

[Research roadmap and issues](https://linear.app/rangos/project/bytespec-db4bf34e79db/overview)

## M0 — Memory baseline

Start with the CPU streaming control. Requires Linux, Python 3.10+ and a
C++20 compiler such as GCC.

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/run_memory.py --sizes 256,1024 --threads 1,2,4,8,16 \
    --repeat 7 --output results/cpu.jsonl --note "AC power; otherwise idle"
```

The runner produces raw JSONL samples and summaries. It measures **logical
streaming throughput**, not hardware DRAM traffic. No NPU or iGPU results
are implied; those require subsequent experiments and the physical laptop.
See [benchmark protocol](docs/benchmark-protocol.md).

All performance claims require reproducible measurements.
