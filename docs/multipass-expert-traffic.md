# Multi-pass expert traffic (GUI-162)

A rejected speculative block can evaluate several positions, then require
a separate correction append. Flattening their routes into one block
implicitly assumes reuse across the two target calls. Report both scenarios
without silently granting that reuse.

Use `speculative.pass_traffic.account_verification_passes` with one complete
layer-to-route mapping per target evaluation, in execution order. Each pass
must contain the same routed layers and a consistent number of positions
across its layers; different passes can have different lengths. Include
rejected positions and correction or bonus appends when actually evaluated.
Do not include prompt prefill unless it is part of the accounting window.

```python
from speculative.pass_traffic import account_verification_passes

report = account_verification_passes(
    [{0: [[0], [1], [2]]}, {0: [[1]]}],
    {0: {0: 10, 1: 20, 2: 30}},
    emitted_tokens=1, accepted_draft_tokens=0,
    nonexpert_bytes=5, drafter_bytes=7,
)
assert report.cold_pass_expert_bytes == 80
assert report.pooled.union_expert_bytes == 60
assert report.cold_pass_modeled_bytes == 92
assert report.cold_pass_bytes_per_accepted_token is None
```

Cold-pass union counts an expert once within each pass, even if it appeared
in a previous pass. The explicitly pooled scenario counts each expert once
across all passes. Unshared bytes count every assignment. All three are
logical weight scenarios, not measurements or physical bounds. Non-expert
and drafter bytes are estimates for the entire verification block and are
added only once. The per-emitted-token aggregation weights blocks by their
actual token counts; there is no cross-block reuse assumption.

Run both original and multi-pass tests with
`python3 -m unittest discover -s tests -p '*traffic.py' -v`.
Real model route capture, counter validation and time measurements remain
separate work.
