# Maple CPU comparison (GUI-218)

Use [ThinkPad Maple](https://github.com/gdassori/bytespec/actions/workflows/thinkpad-maple.yml)
on private master. This is an on-demand, fixed workload. A master push changing
the workflow or supervisor with `[run-maple]` in its commit message also starts
one session. There is no schedule. It shares the [ThinkPad](thinkpad-runner.md)
concurrency group, runner identity checks and AC/temperature rules. A deferred
run exits unsuccessfully so that it cannot be mistaken for evidence.

Each attempt needs curl, Python 3.12+ and 15 GiB free on the temporary
volume. The first session with an empty model cache downloads about 10.9 GB
of weights. Later sessions recheck both local files before reusing them.
The [official CPU build](https://github.com/ggml-org/llama.cpp/releases/tag/b13810)
and both [GGUFs](https://huggingface.co/deepgrove/maple-preview-GGUF/tree/main)
are SHA-256 pinned. No model code is loaded. Temporary model links and binaries
are removed on normal completion, failure or thermal deferral. Only maple.json
is archived for seven days.

- Compare TQ1_0 (A) and TQ2_0 (B), both with the Q4_K output head. Use four
  CPU threads, no GPU layers, 512 batch and microbatch, default warmup, synthetic
  pp512 and tg128 separately, both starting at zero depth.
- Run four paired rounds AB, BA, AB, BA. Each invocation is a fresh process
  with two timed repetitions per test. Pause five seconds and require AC and
  a temperature below 80 C before every command. Poll during commands and
  stop on missing AC/temperature or a reading at or above 95 C.
- Only use a completed job with status `ok`, verified runner, SHA and file
  digests. Recompute with `benchmarks.maple_session.summarize(report["runs"])`.
  Take median tokens/s within each invocation from raw nanoseconds, then the
  median across rounds. For speedup, divide B by A within each round, then
  take the median of those four ratios. File sizes are on-disk bytes.
- This measures short synthetic throughput under OS scheduling. It does not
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

## Persistent model cache

The runner keeps the GGUFs in `~/.cache/bytespec/models-v1/` under the
unprivileged runner account. Verified entries use the full expected SHA-256 as their filename.
The weights stay on that machine across job cleanup. GitHub receives only the
report. The executable archive is fetched and verified separately for each job.

- A hit rehashes the entire file locally. A miss or corrupt entry downloads
  into a private staging file. Only a complete digest match is published by
  atomic rename. Incomplete files cannot be linked into the benchmark.
- Sessions link read-only files into the temporary directory under the original
  model names. A separate filesystem uses a local copy. The cache allows one
  writer at a time. The next lock clears abandoned range scratch files.
- The 24 GiB limit includes reserved space for the incoming file at its maximum
  size. On a miss, older unused entries are evicted first. Active hard links
  are spared. Downloads defer if the limit or 4 GiB free-space reserve cannot
  be met. The original 15 GiB temporary-volume check still applies.
- Look under `files[filename]` for `cache` (`hit`, `miss`, `repaired` or `recovered`),
  `downloaded`, `bytes` and `sha256`. A hit avoids a model download.
  File size does not measure network traffic or retry overhead. Earlier reports
  omit the cache fields.
- Future pinned weight loaders can use `benchmarks.model_cache.materialize`
  with a fresh destination, digest, byte limit, bounded download callback and
  power/temperature check. Keep runtime executables out of this cache.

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

The two downloads share a 110-minute window with a 900-second cap per curl
process. The 145-minute job limit leaves time for verification, cooling,
benchmarks and artifact collection. All models use the same AC and thermal
checks. Each benchmark process still has 150 seconds. The shared concurrency
group can delay an hourly session during the first fill.
