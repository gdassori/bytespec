# ByteSpec

ByteSpec runs T-Qwen4-35B-A3B, a 35B mixture-of-experts language model with
ternary weights, on the integrated GPU of a laptop. It uses Level Zero directly,
with hand-written SIMD16 vISA assembly for the packed ternary matrix products,
and generates about 26 tokens per second on an Intel Arc 140T (January 2027).
The goal is 50.

[Benchmark report](https://gdassori.github.io/bytespec/) ·
[GPU implementation and measurement protocol](runtime/intel/README.md) ·
[Roadmap and issues](https://linear.app/rangos/project/bytespec-db4bf34e79db/overview)

## How it works

- **Whole model on the GPU.** All 40 blocks and the output head run on the GPU.
  The weights are repacked once at load time, and the recurrent state and KV
  cache stay in GPU-accessible memory between steps.
- **Speculative decoding.** The model's own multi-token prediction (MTP) block
  proposes two tokens. The full model then checks three positions in one pass,
  which the code and reports call B3.
- **Exact greedy output.** A proposal is accepted only if the full model would
  have chosen the same token. Every benchmark session compares its tokens with
  reference sequences.
- **Small host program.** A Rust worker loads the model, prepares the inputs and
  submits GPU command lists. A C11 layer calls Level Zero. Python is used for
  tests, analysis and the report, not during timed generation.
- **Native kernels.** Intel's offline compiler builds the OpenCL C and inline
  vISA sources for Arrow Lake-H B0 (IP 12.74.4) ahead of time.

## Test system

| Part | Details |
|---|---|
| Laptop | Lenovo ThinkPad X1 Carbon Gen 13 |
| GPU | Intel Arc 140T, integrated, 8 Xe-cores, up to 2.25 GHz, PCI ID `8086:7d51` revision 3 |
| Processor | Intel Core Ultra 7 255H: 6 P-cores, 8 E-cores, 2 low-power E-cores |
| Memory | 32 GB LPDDR5X-8400, shared by CPU and GPU |
| System | Ubuntu 26.04.1, Linux 7.0, i915 driver, Intel compute runtime 26.05.37020.3 |

The kernels are built for this exact GPU revision, and the benchmark worker
refuses to start on a different one. ByteSpec is a research project and has no
general-purpose command line or server yet.

### Memory

| Part | Size |
|---|---:|
| Model file (`core`) | 11.1 GB |
| Embedding file (`table`), read from disk as needed | 21.8 GB |
| Model weights, packed for the GPU | 11.8 GB |
| MTP weights, packed for the GPU | 1.0 GB |
| Extra weight copies for faster kernels | 0.6 GB |
| Peak use during the benchmark session for PR #176 | 14.8 GB |

Peak use is the largest drop in available system memory. The
[report](https://gdassori.github.io/bytespec/#memory) lists it for each version
that recorded it.

## Repository

| Path | Contents |
|---|---|
| `runtime/intel/` | The active GPU runtime: kernels (`.cl`), Level Zero layer (`target.c`) and Rust worker |
| `runtime/` | Earlier Vulkan and AVX2 runtime, kept as a [separate baseline](runtime/README.md) |
| `benchmarks/` | Benchmark sessions, kernel experiments and evidence checks |
| `speculative/` | Offline speculative decoding experiments and CPU references |
| `report/` | Generator of the [benchmark report](docs/benchmark-report.md) |
| `tests/` | Offline tests, no GPU or model needed |
| `docs/` | Protocols and results of individual experiments |

The NPU and OpenVINO experiments are finished and remain as historical controls.

## Build and test

The offline tests need Linux, Python 3.10 or later, Rust 1.87 or later and a
C and C++20 compiler. Tests that need PyTorch are skipped if it is missing.

```bash
python3 .github/workflows/offline_suite.py
rustc --edition=2021 -Dwarnings --test runtime/intel/b3.rs -o /tmp/b3-tests && /tmp/b3-tests
make -C runtime -j2 test
```

Building the GPU binary also needs the Level Zero headers and a pinned version
of Intel's offline compiler. The
[build workflow](.github/workflows/intel-u27.yml) has the exact packages and
commands. [RUST.md](runtime/intel/RUST.md) explains how to inspect the model files.

## Measurements

GPU benchmarks run only on the laptop above, from a private repository whose
controller accepts reviewed builds. The report publishes their results after
checking the evidence checksums. See [benchmark execution](docs/benchmark-controller.md)
for the process.

Performance claims need repeated trials and a control measured in the same
session, because GPU frequency varies between sessions. CPU and Vulkan results
are comparable only when the model file, input, output and precision agree.

The CPU memory baseline runs on any Linux machine. It measures logical streaming
throughput, not hardware DRAM traffic. See the [protocol](docs/benchmark-protocol.md).

```bash
python3 benchmarks/run_memory.py --sizes 256,1024 --threads 1,2,4,8,16 \
    --repeat 7 --output results/cpu.jsonl --note "AC power; otherwise idle"
```
