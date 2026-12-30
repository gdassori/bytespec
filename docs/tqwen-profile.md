# T-Qwen4 CPU decode profile

This is the [GUI-165](https://linear.app/rangos/issue/GUI-165/evaluate-ternary-and-low-bit-weight-kernels)
short-context CPU experiment. Use the [9.8 GB release](https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF)
with its original Q8_0 per-layer table, text only. The marketing size excludes
the second shard. The two files occupy about 32.8 GB on disk. The existing
cache can retain these files alongside Maple up to 44 GiB with a 4 GiB reserve.

1. Run [cache staging](../.github/workflows/thinkpad-tqwen-cache.yml) once.
   Only the pinned core and per-layer table are accepted. On a failed transfer
   inspect the report before a manual retry. Verified entries survive and the
   downloader resumes from complete ranges. This is separate from inference.
2. On a free ThinkPad queue, run [the profile](../.github/workflows/thinkpad-tqwen-profile.yml).
   Both workflows restrict the device to private master. The explicit push
   markers are `[stage-tqwen]` and `[profile-tqwen]` respectively, restricted
   to changes to the corresponding workflow or supervisor. Neither is scheduled.
   The same dedicated account, single hardware group, AC power, admission
   below 80 °C and stop at 95 °C apply. Keep security mitigations enabled.
3. Check the master SHA, runner name, build and measurement job outcomes,
   binary SHA-256, attempt, ZIP digest and the two independently rechecked
   cache pins. Only profile.json is uploaded from the ThinkPad. Never execute
   the build artifact for analysis. Inspect a deferred or failed report for
   diagnostics only.

## Measurement

The hosted worker builds the [pinned CPU runtime](https://github.com/TernaryNet/llama.cpp/releases/tag/t-qwen4-v1.1-7e92780)
with AVX2, one ggml worker, no GPU layers and a digest-checked CPU dispatch
hook. The CPU driver uses a fresh context per pass, verifies mappings of both
files and runs a fixed English question with greedy selection, no MTP or
vision. A short serial prefill is kept separate. The first generated token
comes from the final prompt position. Each timed step consumes one generated
token and selects the next one, up to 16 steps. The sequence stops on EOG.

The warm-up replays the same sequence. Four new passes run in plain, traced,
traced, plain order on one E-core. Require 8–16 steps per pass with matching
input and selected IDs and full-logit fingerprints across all five passes.
The 64-bit fingerprints are a replay check. Quality and agreement with an
independent implementation remain separate questions.

Each token records decode through logits availability and the greedy scan.
Exclude file verification, model load, setup, prefill, cooling, fingerprinting
and serialization from these durations. The plain measurement still uses
the same driver and disabled-hook branch. Compare traced and plain totals
for timing perturbation. Repetition warms the OS page cache and expert rows.
A single short prompt cannot characterize cold starts or long contexts.

## Reading the evidence

Recompute `benchmarks.tqwen.summary.summarize(report["raw"])` and compare
the returned object with the saved summary. Each traced row stores the
operator, source weight format, normalized weight name, nanoseconds, calls,
active routed slots and inspected slots. Slots are counted per product,
including multiple projections of the same expert. A masked ID is skipped.
Times include the cost of the whole CPU operation, including any work inside
the dispatch. Group percentages use total traced decode plus greedy time.
The residual includes scheduler work, bookkeeping and trace overhead. Plain
rate uses the total number of measured steps divided by summed plain time.

Compare `read_bytes` from /proc/self/io and major and minor faults from
getrusage across warm-up and measured passes. These are process counters
around individual steps. They cannot assign a page fault to a particular
tensor, infer physical DRAM traffic or establish SSD wait time. The digest
passes themselves read both files before inference. Inspect the raw rows
before assigning a kernel priority. Report missing formats or unclassified
work explicitly.

Run offline checks with `python3 -m unittest discover -s tests -p 'test_tqwen*.py'`.

## Opt-in U27_1 comparison

Select `compare_u27` on a manual profile, or include both `[profile-tqwen]`
and `[u27-ab]` on an eligible reviewed master push. The original five-pass
measurement remains the default. The comparison requires at least 18 GiB
available before launch. It uses the same verified weights, one process,
one E-core, a fresh context per pass and the same admission and stop rules.

The hosted build checks the pinned x86 source digest and runs a native
differential test. The driver can retain a decoded copy of contiguous 2D
U27_1 weight matrices. It reuses the release's unpacker, stores signed
codes in one byte each, and preserves the scale and reduction order.
The single-worker table is private to one immutable model lifetime.
It is populated lazily during the first cached prefill. Count its allocation
and setup separately. A 3 GiB allocation cap, unsupported layout or failed
allocation leaves the affected work on the original dot path. Check
`cached_rows` against `total_rows` for actual coverage across each whole pass.
The cache remains resident but disabled in subsequent stock passes.

After one stock warm-up, run stock, cached, cached, stock without tracing,
then repeat the same sequence with tracing. Check every full float logits
vector against warm-up after timing, including prompt positions. Abort on
any mismatch. The raw report includes step fingerprints and counts, never
the vectors. Recompute `benchmarks.tqwen.summary.compare_u27(report["raw"])`.
Use summed plain decode and selection time for the speed ratio. Check both
pair ratios and report setup, memory, page faults and trace perturbation.
Traced U27_1 times cover entire matrix operations and exclude cache binding.
This is a short, repeated prompt comparison, with no guarantee for cold
pages, other prompts, long contexts or more threads.

## Offline archive replay

For the reviewed CPU 6 performance run in `benchmarks/tqwen_evidence.json`,
obtain the original GitHub artifact ZIP before it expires. Keep its ZIP and
profile.json SHA-256 pins from separate upload and driver logs. Run
`python3 -Es -m benchmarks.audit_tqwen comparison.zip attribution.json`
with a new output path. This checks both digests, expected run and build
identity, conditions and model pins before accepting the recorded summary
and ranking the raw operator keys separately for each path.

The [hosted replay](../.github/workflows/audit-tqwen.yml) reads only the
reviewed artifact ID from this repository on private master via manual
dispatch or an eligible `[audit-tqwen]` push. It never runs the model,
extracts archive files to disk or schedules the ThinkPad. The result
depends on the provenance of the reviewed pins. It cannot authenticate
the original hardware independently.
