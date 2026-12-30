# ThinkPad 255H hardware workflow (GUI-217)

[Hardware runs](https://github.com/gdassori/bytespec/actions/workflows/thinkpad-hardware.yml)
are separate from hosted PR tests. The private repository uses the exact
`master` event SHA at minute 07 UTC each hour, on manual dispatch from
`master`, and on master pushes that change the workflow or its supervisor.
A single concurrency group serializes jobs. Scheduling can slip when GitHub
is busy or the laptop is asleep. An offline runner cannot record a session.

## Host and boundaries

Use the dedicated `thinkpad-255h` runner as the unprivileged `bytespec` user
with render access to the Intel GPU and NPU, Git, Python with venv support
(prefer 3.12), and outbound access to GitHub and PyPI. Match all labels in
the workflow. No administrator access, PAT, SSH, or job secrets are needed.
The job checks the account and groups, checks out without persisted credentials
and creates a temporary environment with pinned binary packages matching the
[baseline](thinkpad-2026-12-29.md). pip may retain its download cache.

Runner labels route jobs. They do not isolate a personal laptop from arbitrary
workflows. Keep the repository private, restrict write access to trusted people,
review all workflow changes, and disconnect the runner before allowing untrusted
workflows. Keep PRs on hosted runners. To pause a foreground runner, stop
`run.sh` with Ctrl-C. Disable this workflow in Actions to stop future schedules.

## Evidence and recovery

- Start on confirmed AC with the hottest reported CPU package/core sensor
  below 70 °C. Unknown readings defer the session. During benchmark commands
  the supervisor polls at roughly two-second intervals, stops on loss of AC,
  missing temperature or 95 °C and above, and caps each command at 150 seconds.
  These are experimental guardrails. Firmware retains control of thermal safety.
- Run strict CPU, GPU and NPU MatMul probes at width 256 before the
  [paired experiments](contention-benchmark.md). Wait 30 seconds and recheck
  starting conditions before each CPU mode. Each mode covers 3 randomized
  rounds of 7 cases, 2 seconds per case, width 4096, 256 MiB for copy.
  The run ID seeds both modes. Total job timeout is 12 minutes.
- Read the `THINKPAD_SESSION` log record and `session.json` in the seven-day
  artifact named with SHA, run ID and attempt. Keep the raw probe and
  contention JSON files with it. Only `ok` qualifies as a complete session.
  A green workflow may be `deferred`. Exclude deferred and failed sessions,
  even if partial files exist. A failure before the supervisor starts or a hard
  cancellation may leave only job logs. Inspect these before any retry.
- The reported triple ratios are medians of within-round request throughput
  divided by that device's solo throughput. Compare the same workload, device,
  conditions and versions across independent sessions. Host call overlap
  cannot establish simultaneous device execution. Logical copy bytes do not
  measure DRAM traffic. These synthetic runs establish no LLM speedup.
- The hourly ByteSpec loop tracks run IDs, attempts, tested SHA, links, validation,
  conditions, blockers and next steps in [GUI-217](https://linear.app/rangos/issue/GUI-217).
  Record validated measurements in [GUI-155](https://linear.app/rangos/issue/GUI-155).
  Missing data do not justify a fallback to another device.
