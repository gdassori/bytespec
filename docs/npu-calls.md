# Host work per inference (GUI-220)

Measure how much the supported request path matters with the machine's
existing protections enabled. No elevated access, profiling driver or
configuration changes are needed.

The [Intel Linux NPU v1.39.1 queue](https://github.com/intel/linux-npu-driver/blob/ad10c532ab076ecd89473366a8e488a2944d524b/umd/level_zero_driver/source/cmdqueue.cpp#L264-L384)
submits jobs and supports completion fences. The [driver interface](https://github.com/intel/linux-npu-driver/blob/ad10c532ab076ecd89473366a8e488a2944d524b/umd/vpu_driver/source/os_interface/vpu_driver_api.cpp#L180-L255)
has managed and legacy submission paths. These sources describe possibilities.
They do not identify the path taken by a particular request. The
[OpenVINO NPU plugin](https://github.com/openvinotoolkit/openvino/blob/master/src/plugins/intel_npu/README.md)
uses Level Zero internally. Reusing its tensors is the first comparison
before considering lower-level integrations.

## Reproducing the controls

The guarded ThinkPad session runs both devices after the contention matrix.
Hosted CI checks the production Python API on its own CPU only. For a local
CPU check with the same OpenVINO, telemetry and NumPy versions as the session:

```sh
OPENBLAS_NUM_THREADS=1 python3 benchmarks/npu_calls.py --device CPU --output calls-CPU.json
```

Use a new output file. The CLI accepts only CPU or NPU. The session results
are `calls-CPU.json` and `calls-NPU.json`. Check session status, SHA,
execution devices and power samples first. Each device compiles one static
FP16 batch-one MatMul per width (256 and 2048) with a latency hint and
reuses one request. Eight rounds rotate four methods through all positions.
Each method receives identical inputs in a round. Four warmup calls per
method precede the timed blocks of 16 calls. Compilation, reference
calculation and numerical checks stay outside the timers.

| Path | Timed input and submission |
| --- | --- |
| mapping | NumPy dictionary with default output ownership, as in the original probe |
| shared_output | Same inputs with OpenVINO output sharing |
| request_tensors | Copy into the request's input tensor and use shared outputs |
| async_wait | Same input copy, asynchronous dispatch and immediate completion wait |

All paths copy the output into a separate slot before reuse and validate
every element against FP32. The first path may pay an extra Python return
copy. Shared output lifetime ends on reuse. The async control deliberately
has one outstanding request to model a dependency, without claiming overlap.

## Interpretation

Per round divide the mapping median by the alternative median in nanoseconds.
A ratio above one favors the alternative. Report all paired ratios and their
median. Individual times include preparing the input, calling OpenVINO,
waiting for completion and consuming the output. Width sensitivity is a
clue about fixed overhead. The graph and transfer size also change.

Each block has wall nanoseconds, [process resource usage](https://man7.org/linux/man-pages/man2/getrusage.2.html)
(user and system CPU microseconds, voluntary and involuntary switches and
page faults) and request timings. Divide counters by calls per block if
comparing normalized costs. CPU times aggregate all threads and can exceed
wall time. Waiting for hardware may consume little CPU. Switch counts are
not system call counts. Driver work, scheduler activity, memory copies and
Python overhead are not individually isolated. No residual or counter
identifies the causal cost of CPU mitigations.

After verifying the Actions ZIP digest, run the [offline audit](../benchmarks/audit_npu_calls.py)
from the repository root with the three JSON reports there. Set the environment
variables to the tested commit, Actions run ID and attempt number.

```sh
python3 -m benchmarks.audit_npu_calls --session session.json \
    --cpu calls-CPU.json --npu calls-NPU.json --sha "$TESTED_SHA" \
    --run-id "$RUN_ID" --attempt "$ATTEMPT" --output calls-audit.json
```

Read `median_ratio` alongside the aggregate results. `paired_wins`
counts rounds with a strictly faster median request than mapping. Ties do
not count. `total_wall_mapping_over_mode` divides summed mapping block
time by summed alternative block time at the same width on the same device.
This second ratio includes stalls and timed loop overhead. Both ratios
favor the alternative above one, but they can disagree. Report both when
choosing a path and check repeatability across independent sessions.
`system_cpu_over_wall` divides the total system CPU microseconds converted
to nanoseconds by `total_block_wall_ns` for those same blocks. This is a
process resource ratio that may exceed one, including when threads run
concurrently. It cannot be interpreted as a removable fraction of latency.

A 2.6× improvement would require removing about 61.5% of serial elapsed time
if nothing else changed. This arithmetic is a plausibility check. It cannot
attribute a speedup to security settings. Confirm any material improvement
with a matched, numerically correct model and real decode workload before
changing the inference path. Do not extrapolate token throughput from MatMul.
