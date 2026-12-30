# Maple CPU comparison (GUI-218)

Use [ThinkPad Maple](https://github.com/gdassori/bytespec/actions/workflows/thinkpad-maple.yml)
on private master. This is an on-demand, fixed workload. A master push changing
the workflow, supervisor or range downloader with `[run-maple]` in its commit message also starts
one session. There is no schedule. It shares the [ThinkPad](thinkpad-runner.md)
concurrency group, runner identity checks and AC/temperature rules. A deferred
run exits unsuccessfully so that it cannot be mistaken for evidence.

Each attempt needs curl, Python 3.12+ and 15 GiB free on the temporary
volume. A cold session fetches about 5 GB of TQ1_0 weights and constructs
TQ2_0 locally. Later sessions recheck both local files before reusing them.
The [official CPU build](https://github.com/ggml-org/llama.cpp/releases/tag/b13810)
and both [GGUFs](https://huggingface.co/deepgrove/maple-preview-GGUF/tree/main)
are SHA-256 pinned. No model code is loaded. Temporary model links and binaries
are removed on normal completion, failure or thermal deferral. Only maple.json
is archived for seven days.

- Compare TQ1_0 (A) and TQ2_0 (B), both with the Q4_K output head. Use one
  thread, no GPU layers, 512 batch and microbatch, default warmup, synthetic
  pp512 and tg128 separately, both starting at zero depth.
- Schema v3 selects the first available E-core in the kernel's cpu_atom list
  and checks process affinity before launching any children. The session
  restores its original CPU mask on exit. The four-thread trials with
  [unrestricted affinity](https://github.com/gdassori/bytespec/actions/runs/52698893134)
  and [four E-cores](https://github.com/gdassori/bytespec/actions/runs/52700093606/attempts/2)
  hit the thermal stop. Keep v1 and v2 reports separate from v3.
- Run four paired rounds AB, BA, AB, BA. Each invocation is a fresh process
  with two timed repetitions per test. Idle for 90 seconds before each of
  the eight invocations, outside the timed work. The session with five-second
  pauses had a [thermal stop in the second pair](https://github.com/gdassori/bytespec/actions/runs/52701993920).
  Require AC and a temperature below 80 C before every command. Poll during commands and
  stop on missing AC/temperature or a reading at or above 95 C.
- Only use a completed job with status `ok`, verified runner, SHA and file
  digests. Recompute with `benchmarks.maple_session.summarize(report["runs"])`.
  Take median tokens/s within each invocation from raw nanoseconds, then the
  median across rounds. For speedup, divide B by A within each round, then
  take the median of those four ratios. File sizes are on-disk bytes.
- This measures short synthetic throughput on one E-core. It does not
  establish a quality difference, application latency, memory traffic, optimal
  thread count or sustained performance. The four rounds share a session.

## Offline artifact check

Check the successful job, runner name `thinkpad-255h`, expected workflow
inputs and matching attempt in Actions first. Use the original ZIP without
extracting it. Supply the ZIP's SHA-256 from Actions, the 40-character ByteSpec
revision, run ID and attempt from the run page. Use the matching session
protocol when replaying older results.

```sh
python3 -m benchmarks.audit_maple "$ZIP" --sha256 "$DIGEST" \
  --revision "$SHA" --run-id "$RUN_ID" --attempt "$ATTEMPT"
```

The verifier checks the recorded file pins, session identity, ordered guard
samples, CPU configuration, raw timings and saved summary. Only the ZIP is
hashed offline. The runner performed the model and runtime hashes. Sampled
temperatures cannot rule out spikes or throttling between observations.

The output gives sample standard deviations across four round medians
(tokens/s) and four paired ratios (unitless). `ratio_by_order` gives the
median TQ2_0/TQ1_0 ratio with TQ1_0 first (AB) and second (BA). Values above
1 favor TQ2_0. Each order has only two pairs, so use this split as a check
for order sensitivity. It cannot establish causation or statistical significance.

## Range transfer recovery

A dropped HTTP/2 stream interrupted the first TQ2_0 batch on the ThinkPad.
The model downloader uses HTTPS with HTTP/1.1 and up to two retries per
range, including interrupted transfers. Each GET writes to a separate
temporary file so curl can discard incomplete data on retry. Use curl 7.71+
with parallel transfer support. The existing time limits, HTTP 206 checks,
byte counts and whole-file digest check still apply.

## Persistent model cache

The runner keeps the GGUFs in `~/.cache/bytespec/models-v1/` under the
unprivileged runner account. Verified entries use the full expected SHA-256 as their filename.
The weights stay on that machine across job cleanup. GitHub receives only the
report. The executable archive is fetched and verified separately for each job.

- A hit rehashes the entire file locally. A miss or corrupt entry uses
  a private staging file. Only a complete digest match is published by
  atomic rename. Incomplete files cannot be linked into the benchmark.
- Sessions link read-only files into the temporary directory under the original
  model names. A separate filesystem uses a local copy. The cache allows one
  writer at a time. The next lock clears abandoned range scratch files.
- The shared 44 GiB limit (Maple and T-Qwen4) includes reserved space for the incoming file at its maximum
  size. On a miss, older unused entries are evicted first. Active hard links
  are spared. Downloads defer if the limit or 4 GiB free-space reserve cannot
  be met. The original 15 GiB temporary-volume check still applies.
- Look under `files[filename]` for `cache` (`hit`, `miss`, `repaired` or `recovered`),
  `downloaded`, `repacked`, `bytes` and `sha256`. A hit avoids a model download.
  File size does not measure network traffic or retry overhead. Earlier reports
  omit the cache fields.
- Future pinned weight loaders can use `benchmarks.model_cache.materialize`
  with a fresh destination, digest, byte limit, bounded download callback and
  power/temperature check. Keep runtime executables out of this cache.

### Local TQ2_0 preparation

When TQ2_0 is absent, use the verified TQ1_0 cache entry to generate the
same file locally. The [GGML reference block layouts](https://github.com/ggml-org/llama.cpp/blob/b13810/ggml/src/ggml-quants.c)
represent the same ternary integers. Each block retains both original scale
bytes. The repacker translates the 168 ternary tensors and updates their
directory entries and all offsets. Other data, including the Q4_K head, are
copied. This is specific to the pinned Maple GGUFs. It runs outside the timer,
with AC and thermal checks and a 600-second conversion limit.

If metadata differs, try replacing only the header with the same-length
prefix from DeepGrove. In either case, the cache independently requires the
original TQ2_0 SHA-256 before publication. A failed conversion publishes
nothing. A successful conversion records `repacked: true`, `downloaded: false`
and whether a header transfer occurred in `model_transfers[name].network_header`.
Only TQ1_0 weight downloads use the resumable path below.

### Resuming an interrupted transfer

The official LFS pointers for [TQ1_0](https://huggingface.co/deepgrove/maple-preview-GGUF/raw/main/maple-preview-TQ1_0-head-Q4_K.gguf)
and [TQ2_0](https://huggingface.co/deepgrove/maple-preview-GGUF/raw/main/maple-preview-TQ2_0-head-Q4_K.gguf)
pin 4,984,016,416 and 5,901,782,560 bytes respectively. Each guarded curl
batch requests at most four 64 MiB ranges over HTTPS. The client checks
HTTP 206 and each length before appending in byte order. The server must
support ranges. Reserve up to 256 MiB for scratch files within the cache limit.

A private `.resume-<sha256>` prefix can survive an interrupted job. The next
attempt starts at its length. Only the complete file with matching SHA-256
and exact length becomes a cache entry. A digest mismatch discards the staged
file. A complete staged file verified without a new request is `recovered`.
For transfers, `model_transfers` records the initial offset and staged byte
count. Neither field certifies file integrity or bytes on the wire.

Model transfers share a 75-minute window with a 900-second cap per curl
process. The 145-minute job limit leaves time for verification, cooling,
benchmarks and artifact collection. All models use the same AC and thermal
checks. Each single-thread benchmark process has 300 seconds. The shared concurrency
group can delay an hourly session during the first fill.

## Which weights could a two-position verifier reuse? (GUI-165)

Run `python3 -m benchmarks.maple_weights` offline. The 24 scenarios vary the
packing, reuse of the output head, reuse of the attention projections and
synthetic routing overlap. No model download or hardware run is involved.

The [Maple config](https://huggingface.co/deepgrove/maple-preview/blob/main/config.json)
and [layer definitions](https://huggingface.co/deepgrove/maple-preview/blob/main/modeling_maple.py)
give 24 layers with 8 of 256 experts active. Each expert has three
2048 by 512 projections. Q and O each span 2048 channels, K and V each
span 512. The full output head projects 2048 channels to 151936 logits.
Assume the [published variants](https://huggingface.co/deepgrove/maple-preview-GGUF)
use ternary matrices for experts and attention, with the same Q4_K head.
[GGML b13810 layouts](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/ggml/src/ggml-common.h#L300-L372)
use 54, 66 and 144 bytes per 256 weights respectively, including metadata.

| Modeled packed weights per position (MiB) | TQ1_0 | TQ2_0 |
| --- | ---: | ---: |
| Full Q4_K output head | 166.92 | 166.92 |
| Q, K, V and O projections | 50.63 | 61.88 |
| Selected experts | 121.50 | 148.50 |
| Total of these projections | 339.05 | 377.30 |

Counting **all** experts for storage instead reproduces the pinned files'
917,766,144-byte size difference. Common tensors cancel in the subtraction.
Independently, replacing the head alone predicts 447,299,584 extra bytes for
both [TQ1_0 with F16 head](https://huggingface.co/deepgrove/maple-preview-GGUF/raw/main/maple-preview-TQ1_0-head-F16.gguf)
and [TQ2_0 with F16 head](https://huggingface.co/deepgrove/maple-preview-GGUF/raw/main/maple-preview-TQ2_0-head-F16.gguf).
Both differences match the published file sizes without downloading weights.
These checks cannot establish the actual loaded layout, repacking,
cache hits, DRAM traffic, latency or quality. The table omits embeddings,
routers, norms, activations, KV state and all execution overhead.

For K=1 the target evaluates two positions. With no truncation or early
stop it emits one correction on rejection or two tokens on acceptance.
Let S be the single-position projection bytes, P the pair bytes and a the
mean acceptance probability. Long-run projection bytes per emitted token
fall below S when `P / (1 + a) < S`, or `a > (P - S) / S`. Charge rejected
work too. The ratio uses totals over blocks, never an average of per-block
ratios. A threshold of one or more leaves no possible saving.

| Assumptions for two positions | TQ1_0 break-even | TQ2_0 break-even |
| --- | ---: | ---: |
| Disjoint experts, reuse attention only | 85.07% | 83.60% |
| Disjoint experts, reuse head only | 50.77% | 55.76% |
| Disjoint experts, reuse both | 35.84% | 39.36% |
| Four shared experts per layer, reuse both | 17.92% | 19.68% |

These are illustrative thresholds with zero incremental draft cost.
`pair_budget` also accepts actual selected IDs, two rows of eight distinct
IDs per layer, and `extra_pair_bytes` for incremental work. It charges
[the union of experts per layer](expert-traffic.md) once. Full reuse
requires implementation support even when IDs match. Keep the same
accounting boundary for the single and paired cases.

Profile the output head and attention alongside the ternary kernels.
Compare a two-row head to two single-row calls with identical logits and
include dispatch, packing, draft, verification and rollback in end-to-end
timing. The model alone cannot predict a throughput gain.
