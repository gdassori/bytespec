# Maple CPU comparison (GUI-218)

Use [ThinkPad Maple](https://github.com/gdassori/bytespec/actions/workflows/thinkpad-maple.yml)
on private master. This is an on-demand, fixed workload. A master push changing
the workflow or supervisor with `[run-maple]` in its commit message also starts
one session. There is no schedule. It shares the [ThinkPad](thinkpad-runner.md)
concurrency group, runner identity checks and AC/temperature rules. A deferred
run exits unsuccessfully so that it cannot be mistaken for evidence.

Each attempt needs curl, Python 3.12+, 15 GiB free and about 10.9 GB of downloads.
The [official CPU build](https://github.com/ggml-org/llama.cpp/releases/tag/b13810)
and both [GGUFs](https://huggingface.co/deepgrove/maple-preview-GGUF/tree/main)
are SHA-256 pinned. No model code is loaded. Temporary weights and binaries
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
