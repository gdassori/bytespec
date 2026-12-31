# Native Intel inference on Linux

## T-Qwen4 target and verification

The hosted build compiles mat.cl, ops.cl and io.cl offline for ARL-H B0
and embeds the IR-free ZeBin in bytespec-intel-target.so. The C11 launcher
uses Level Zero. Python records two fixed programs for the pinned checkpoint.
Each round submits one closed list containing the embedding, all 40 text
blocks, the complete 248,320-row head and greedy selection. The GPU owns
recurrent and KV updates, including speculative rollback. Host work includes
one-time packing, token history, sparse compressed input reads, submission,
result validation and NPU coordination. No CPU model fallback is provided.

The intel-decode workload runs the target alone, resets state and repeats
with the OpenVINO MTP drafter on the NPU. The draft head covers 40,960
tokens. Both timed arms produce 64 tokens after warm-up with FP32 KV.
The supervisor checks both streams against the same six-thread CPU digest.
Preparation and warm-up are excluded from throughput. Queue time includes
synchronization and should not be interpreted as a GPU hardware counter.

The T3_2 probe compares a direct unpack with a lossless 2-bit layout and
inline SIMD16 vISA multiply-adds for two positions over 4,096 expert rows.
It verifies every output bit across arms, checks 128 values against a scalar
reference and times five ABBA cycles after 16 warmups. Its ratio includes
both layout and arithmetic changes. Physical register allocation and final
instruction selection are handled by Intel's compiler.

## U27_1 projection experiment

This is a single GPU kernel experiment, not a decoder. The test uses all 207,360
physical rows of the pinned Qwen4 low vocabulary shard, one fixed nonzero
2048-element FP32 input, and no shortlist. It does not apply the inverse token
permutation, run the high shard, generate text or use the NPU.

Both entry points have the same row mapping, lossless packing, activation,
FP32 accumulation and SIMD16 subgroup reduction. The source 80-byte U27_1
block becomes 64 bytes of low nibbles, 16 bytes of high bits and a 4-byte
scale widened exactly from binary16. Each lane reads columns spaced 16
elements apart. Only the multiply-add chain changes. The control uses the
compiler's fma and the other arm spells out Intel vISA mad. The compiler
still generates the physical EU instructions and allocates registers.
The two arms may compile to equivalent machine code.

The hosted workflow builds a device-specific, IR-free zebin for 8086:7d51
PCI revision 3 using Intel's offline compiler. It checks the embedded product
configuration against ARL-H B0 (IP 12.74.4) before embedding the binary in a C11
Linux executable. Level Zero loads the native module and handles memory,
submission and timestamps. There is no OpenCL runtime call, Vulkan, CUDA,
llama.cpp or CPU fallback. The private controller checks the master revision,
build and artifact digests before running the experiment on the ThinkPad.

After one warmup per arm the launcher measures five ABBA cycles. Each sample
covers one projection. Global kernel clock ticks and the synchronous launch
wall clock are distinct. Preparation, readback checks, file I/O and warmups
are excluded. Each launch must reproduce its warmup output. The supervisor
requires bitwise parity across all rows and checks 128 evenly spaced rows
against a scalar CPU projection before publishing medians. A speed ratio
applies only to this projection and must not be reported as a token rate.

Offline packing, measurement and parity checks:

    python3 -m unittest discover -s tests -p 'test_intel*.py'
