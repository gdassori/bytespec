# Two-position Maple projection control (GUI-165)

The [projection estimate](maple.md) puts the common Q4_K head at 175,030,272
bytes. This experiment times two ways to use those packed weights for two
positions on one E-core of the ThinkPad 255H. It is separate from the
[stock comparison](maple.md) and the hourly contention session.

## Contract

Use the [Maple head workflow](../.github/workflows/thinkpad-maple-head.yml)
on private master only. Use manual dispatch or an opt-in `[run-head]` push
touching the workflow or its supervisor. There is no scheduled model run.
The dedicated user, serialized ThinkPad group, AC, initial temperature
below 80 °C and stop at 95 °C are unchanged. No privileged access is used.
A missing system C compiler, missing weight file or unsuitable environment
defers the job. Reuse the verified TQ2_0 variant from the runner cache
without any network fallback. No input weights or binaries are uploaded.

The supervisor verifies the complete GGUF against the existing size and
SHA-256 pin before extracting `output.weight` from the same file descriptor.
It requires Q4_K, shape 2048 by 151936 and 32-byte alignment. The C binary
and the extracted tensor live in a temporary directory. The JSON report
records both digests, source digest, compiler and flags, affinity, guards
and paired timings in nanoseconds.

## Work measured

The native kernel uses the [GGML Q4_K layout](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/ggml/src/ggml-common.h#L356-L372).
Each 256-weight block has two FP16 multipliers, eight 6-bit scales, eight
6-bit minima and 128 packed bytes. Two deterministic signed int8 input
vectors (xorshift32 seeds 165 and 166, common scale 1/128) stand in for
hidden states. Their sums are prepared before timing. The block computes
`(d * sum(scale * q * x) - dmin * sum(minimum * x)) / 128`, with the final
power-of-two factor applied after summing blocks.

- A is two sequential one-vector AVX2 projections.
- B processes both vectors in the same loop, sharing the unpacked weights.

The program first computes every output with a scalar decoder. One warm-up
of each path precedes eight pairs in alternating AB and BA order. Each path
must reproduce all 303,872 float outputs bit for bit on every invocation.
Both timers include projection arithmetic and output writes. Compilation,
loading, activation preparation, clearing the destination, reference
calculation and validation are excluded. A failed run supplies no result.

## Checking evidence

Check the job conclusion, runner, SHA, attempt, original ZIP SHA-256,
`head.json` identity, AC and thermal history, model and source pins, and
single E-core affinity. Recompute `benchmarks.maple_head.summarize(raw)`
and compare it with the saved summary. Report the median of the paired
A/B duration ratios, both order splits, wins and the ratio of total times.
Above one favors B. Eight dependent pairs in one session cannot establish
a sustained speedup. The byte count describes a tensor, not measured DRAM
traffic. These kernels do not run llama.cpp inference or predict accepted
tokens, application latency, throughput or quality.

Run the offline suite with `python3 -m unittest discover -s tests -p 'test_maple_head*.py'`.
The native fixture requires Linux, cc, AVX2 and F16C. The fixture uses
independently encoded blocks, never real weights.

## TQ2_0 attention projections

Select `tq2` in the same workflow or opt in with `[run-tq2]` on an eligible
push. Use exactly one marker. Manual dispatch defaults to `head`. The same
runner, cache, affinity and thermal checks apply. This option also requires
AVX-VNNI and compiler support for both ISA builds.

The supervisor verifies the entire file and extracts Q, K, V and output
matrices from each of 24 layers in that order. They contain 2048, 512, 512
and 2048 rows per layer respectively, all with input width 2048. The 96
packed tensors occupy 64,880,640 bytes in total. Each block uses 64 bytes
of two-bit codes and an FP16 scale. The integer dot uses the unsigned codes
and subtracts the activation sum for the block to center the codes at zero.

The two fixed input vectors described above are reused across all matrices.
This isolates projection costs. No intermediate results feed the next
matrix. No routing, attention, KV updates, output head or sampling is timed.

| ID | Instruction set | Two positions |
| --- | --- | --- |
| A | AVX2 | Separate passes |
| B | AVX2 | Fused pass |
| C | AVX-VNNI | Separate passes |
| D | AVX-VNNI | Fused pass |

The program checks 1,966,080 integer block dots per method against a scalar
reference before measurement. All 245,760 outputs per method must match
the scalar float results bitwise every round. The eight rounds repeat
`ABDC BCAD CDBA DACB` twice, balancing position and immediate predecessors
within each set of four rounds. In `tq2.json`, the `ns` array is always
in ABCD order, independent of the execution order. Each entry includes both
positions. Verify the recorded spans, digests, compile flags and guard history,
then recompute `benchmarks.maple_tq2.summarize(raw)`. Ratios above one favor
the denominator. Inspect wins and total times alongside paired medians.

Run `python3 -m unittest discover -s tests -p 'test_maple_tq2.py'` for the
layout, integer and timing controls. Native comparisons require AVX-VNNI.
