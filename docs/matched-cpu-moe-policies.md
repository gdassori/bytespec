# Matched synthetic MoE policy comparison (GUI-160)

Run from the repository root with CPU PyTorch installed:

    OMP_NUM_THREADS=1 python -m speculative.compare_cpu_moe > cpu-moe-policies.json

The JSON contains eight predeclared synthetic cases (four target seeds, each
with a correlated dense drafter and an independently seeded dense drafter),
with separate fresh caches/controllers for every policy. Compare K=0, each
fixed K=1..4 (clipped at the budget boundary), acceptance-only adaptation,
and acceptance plus expert-cost adaptation. The adaptive settings are the
same except for enabling the expert-cost window. All emitted sequences must
match a separately recomputed full-prefix greedy oracle.

The correlated drafter shares base attention weights but omits the MoE layer.
Neither drafter nor target is trained; no oracle tokens are fed to drafting.
No tuning on the evaluation outputs is performed. EOS can shorten a case.
Report individual cases, not only averages or favorable cases.

Expert bytes are actual selected-route logical cold-pass expert-weight counts
for completed decode passes, including rejected proposals and corrections.
Prompt prefill is excluded. Modeled draft bytes, other bytes, stage rates
and fixed latency are explicit illustrative assumptions in the priors. Draft
cost is charged for all proposed tokens, including rejected tokens. Modeled
seconds use observed logical expert bytes, not the controller's predictions.
No wall-clock time, measured DRAM, NPU execution or speedup is claimed.
A real held-out trained-model workload and physical measurements remain
required for the hardware decision. The synthetic comparisons need not favor
the adaptive policies; a negative result is valid.
