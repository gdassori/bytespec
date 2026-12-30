# ThinkPad 255H hardware workflow (GUI-217)

Hardware runs on the private self-hosted controller after a same-repository
PR updating the reviewed request merges to master. The controller verifies
the public master revision and its successful CI receipt. A single concurrency
group serializes jobs. Public CI never executes benchmark code on the laptop.

## Host and boundaries

Use the dedicated `thinkpad-255h` runner as the unprivileged `bytespec` user
with render access to the Intel GPU and NPU, Git, Python 3 and outbound
access to GitHub, Astral and PyPI. Match all labels in
the workflow. No administrator access, PAT, SSH, or job secrets are needed.
The job checks the account and groups, checks out without persisted credentials
and creates a temporary environment with pinned binary packages matching the
[baseline](thinkpad-2026-12-29.md). The system Python
supervises the session.
Pinned uv provisions CPython 3.12.15 under the runner account and can retain
its managed interpreter and wheel cache. Each job gets a fresh virtual environment.
No system Python packages are installed.

Check `device_access` in session.json even on deferred runs. A true
`render_on_login` with a false `render_in_process` indicates that the running
process needs a fresh login after a group change. Only the owner can correct
host permissions. Do not grant the runner sudo or make device nodes world-writable.

Runner labels route jobs. They do not isolate a personal laptop from arbitrary
workflows. Keep the repository private, restrict write access to trusted people,
review all workflow changes, and disconnect the runner before allowing untrusted
workflows. Keep PRs on hosted runners. To pause a foreground runner, stop
`run.sh` with Ctrl-C. Disable this workflow in Actions to stop future schedules.

## Evidence and recovery

- Require confirmed AC before starting and throughout the session. Unknown
  or lost AC defers work. Command timeouts remain in force.
- New sessions record `thermal_policy=cpu_telemetry_only`. The fields
  `start_below_c` and `stop_at_c` are null. The supervisor logs the hottest
  readable package or core sensor as `cpu_max_c`, or null if unavailable.
  Temperature never delays or terminates a benchmark. System and firmware
  settings stay unchanged. Keep fixed intervals between trials. Samples
  cannot establish the absence of throttling. Audit older reports under
  their recorded schema and keep different protocols separate.
- The version 2 MTP NPU diagnostic checks two adjacent-embedding controls
  against the real pinned Qwen4 block 40. It collects six timed calls per
  input and compares ingress, HC mix, injection, pre-rotation Q and K, V
  and raw gate against CPU outputs. These times cover only that subgraph.
- Run strict CPU, GPU and NPU MatMul probes at width 256 before the
  [paired experiments](contention-benchmark.md). Wait 30 seconds and recheck
  starting conditions before each CPU mode. Each mode covers 3 randomized
  rounds of 7 cases, 2 seconds per case, width 4096, 256 MiB for copy.
  The run ID seeds both modes. Total job timeout is 12 minutes.
- Verify the private log archive, all numbered chunks, every file digest
  and the session identity. Retain raw observations privately. Only complete
  `ok` sessions qualify. Inspect any failure or deferral before another run.
- The reported triple ratios are medians of within-round request throughput
  divided by that device's solo throughput. Compare the same workload, device,
  conditions and versions across independent sessions. Host call overlap
  cannot establish simultaneous device execution. Logical copy bytes do not
  measure DRAM traffic. These synthetic runs establish no LLM speedup.
- The hourly ByteSpec loop tracks run IDs, attempts, tested SHA, links, validation,
  conditions, blockers and next steps in [GUI-217](https://linear.app/rangos/issue/GUI-217).
  Record validated measurements in [GUI-155](https://linear.app/rangos/issue/GUI-155).
  Missing data do not justify a fallback to another device.
