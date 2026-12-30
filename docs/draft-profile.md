# Matched full-prefix draft profiling (GUI-157)

This is a proposal-only benchmark, not an end-to-end speculative decoding
benchmark. Run using a local exported draft checkpoint and a version-1
sequential greedy trace manifest whose tokenizer and token-ID space match
the actual draft and target exports. Pin the source checkpoint revision,
export configuration and driver/runtime versions separately. For the 255H,
the OpenVINO 2026 NPU guide specifies symmetric 4-bit compression, group
size 128 for smaller models, and ratio 1.0; this is a candidate export
configuration, not proof of compatibility for any specific checkpoint.
See https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html.

```bash
python -m speculative.profile_drafter \
    --manifest traces/held-out.json --model draft-export \
    --model-revision YOUR_PINNED_CHECKPOINT_AND_EXPORT_ID \
    --target-tokenizer target-export/tokenizer.json \
    --devices CPU NPU --depths 1 2 4 8 --offsets 0 8 32 \
    --warmup 2 --repeats 10 --output results/draft-profile.json
```

The runner validates the manifest and tokenizer hash and rejects an absent
requested device before loading a model. The model revision is a caller
label, not a verified upstream checkpoint revision. The runner now hashes
every regular file in the export directory, including IR weights, tokenizer
and configuration, before and after the profiling phase. The report retains
the sorted file manifest, total byte count and canonical SHA-256. Hashing is
outside the timed profiling phase, but may warm the filesystem page cache.

To pin the exact local export across sessions:

```bash
python -m speculative.export_identity draft-export
```

Copy the reported SHA-256 into `--expected-export-sha256` for subsequent
runs. Mismatches fail before model loading; persistent changes during a run
invalidate the report. The optional expected digest must come from a trusted
reference, not just a newly generated digest of an unknown export.
The local directory must be immutable throughout the experiment; copy or
dereference symlink-based snapshots before use. Symlinks and special files
are rejected, and outputs and runtime caches must live outside the export.
This is content identity, not proof of source authenticity, atomic snapshot
isolation, model compatibility, or actual silicon execution.

See the [OpenVINO GenAI export guide](https://openvinotoolkit.github.io/openvino.genai/docs/guides/model-preparation/convert-to-openvino/)
for the export workflow.
It clips requests to leave space for a correction or bonus, skips positions
with no remaining positive draft budget, and uses the same committed target
prefixes and seeded case order for each device. The device order is shuffled
once per run. It passes no uncommitted continuation to the drafter. Repeated
greedy proposals must match within each device; differences across devices
are retained as explicit parity results rather than hidden or retried.
Accepted-prefix counts are comparisons against the offline target trace,
not online verifier throughput.

Pipeline construction, first call at each case, and warm repeated calls
are reported separately. Every measured interval, including discarded warmups,
must be finite and nonnegative; invalid clocks fail the profile. Even-sized
sample medians avoid intermediate overflow while preserving finite legacy
schema-v1 medians. First call at a case is not necessarily a cold
runtime call. Full-prefix replay may benefit from implementation-specific
caching. Timing includes host orchestration and does not isolate prefill,
decode, compilation or device execution. Run independent processes and
multiple seeds under matched power/thermal conditions before drawing
performance conclusions.

The runtime device is an explicit request; inventory is not proof of actual
GenAI execution. The report always sets execution_verified=false. Obtain
separate runtime/device tracing before claiming NPU LLM execution. No physical
DRAM bytes, SRAM residency, energy or target speedup are established here.
Synthetic trace and fake-runtime tests are not physical accelerator evidence.

## Proposal depth consistency (GUI-157 / GUI-160)

For each device independently, the report compares every pair of requests
at the same case and committed offset. A longer greedy proposal should
start with the shorter proposal if the backend is depth-invariant. The
diagnostic records both requested and effective depths, overlap length,
and the zero-based first mismatch index (null for a match). A shared early
EOS is a valid match. Requests clipped to the same effective depth are
reported separately rather than counted as cross-depth evidence.

A status of `no_mismatch_observed` means only that the sampled positive
cross-depth pairs matched and no clipping control failed.
`insufficient_cross_depth_coverage` means no distinct effective depths
were compared; `mismatch` identifies at least one inconsistent pair.
These diagnostics reuse the existing repeated proposals without additional
inference calls or changes to the timed intervals. A report can have
status ok while containing a mismatch: preserving this evidence is
intentional.

This is not a statistical guarantee on unseen prompts, nor a test of
silicon execution or acceptance calibration under future workloads.
Do not enable pooled acceptance automatically based on a passing audit.
Keep the exact export fingerprint, runtime configuration and device
separate when comparing results. See [pooling ablation](pooling-ablation.md)
for the synthetic negative control.

## Offline conditional acceptance and cost (GUI-157 / GUI-160)

```bash
python -m speculative.summarize_draft_profile \
    --manifest traces/held-out.json --profile results/draft-profile.json \
    --output results/draft-summary.json
```

Use a successful v1 profile with a rechecked export and the original manifest
bytes. The command checks the trace and tokenizer fingerprints, provenance,
declared export pin (if present), complete request grid per device, budgets,
proposal validity, accepted prefixes and repeated timing samples. It records
the profile SHA-256 for lookup of the original runtime and raw evidence.
Keep both inputs. This offline consistency check cannot authenticate a report,
rehash the original export or verify model revision or hardware execution.

Each group covers one requested device, workload, effective depth and
requested depth. Distinct requests clipped to the same effective depth
remain separate. Each context contributes once regardless of timing repeats.
At each one-based position, `reached` counts matched prefixes that reached
an observable comparison, including the first mismatch. `accepted` counts
matches there. The conditional fraction is null if no comparison was made.
Neither a discarded suffix nor positions beyond EOS supply further trials.

The summary retains the validated `pipeline_load_seconds` once per device,
separately from proposal costs. A single construction measurement is not a
cold-start distribution or evidence of device compilation time alone.
`median_first_call_seconds` summarizes first calls across contexts.
`median_warm_seconds` is the median of per-context repeated-call medians.
Both describe full-prefix host wall time for the proposal, including short
outputs. Prefix lengths can vary within a group. These are descriptive
statistics on the selected offsets, without any automatic policy changes.
Use separate calibration and evaluation traces when fitting a controller.

When both devices are requested, the offline summary also reports matched
CPU/NPU comparisons grouped by workload, effective depth, and requested
depth. Both the median of per-request CPU/NPU warm-time ratios and the ratio
of summed per-request warm medians use only identical-proposal requests with
positive, finite, representable ratios. The summed ratio weights longer
requests by their duration; it is not the median ratio or a sum of all raw
samples. Empty or unrepresentable reductions are null. Divergence and
missing-ratio counts remain visible in each group. Clipped requested depths
are not pooled. These descriptive host timing diagnostics do not establish
NPU execution, end-to-end speedup, or independent-session uncertainty.
