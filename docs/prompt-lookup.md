# GUI-158: Model-free prompt lookup baseline

The greedy prompt-lookup drafter implements the same propose(prefix, depth,
remaining) contract as the stateless OpenVINO adapter. It searches only the
committed token history (prompt plus accepted output), choosing the longest
matching suffix and then the latest earlier occurrence. Overlapping matches
are allowed but proposals never extend beyond observed history. No match
returns an empty proposal. EOS and both context and generation budgets are
respected; one slot is reserved for the target correction or bonus token.

The target must still verify every proposal. Use the actual committed prefix
after each rejection. This baseline does not provide stochastic draft
probabilities. The implementation is a simple scan, not an optimized index:
for context length N and maximum n-gram M, worst-case matching work is
O(N*M^2) token comparisons. It loads no draft model but does consume CPU
time and memory traffic; do not model those costs as zero without evidence.

Run from the repository root:

    python3 -m unittest discover -s tests -p test_prompt_lookup.py -v
    python3 -m unittest discover -s tests -p test_reference.py -v

Tests include 500 seeded comparisons with an independently structured
matching oracle and a synthetic position-only target restart test. These
are correctness tests, not model acceptance or performance measurements.

Next: replay matched target token traces for code, math and prose and report
acceptance histograms, no-match rates, emitted tokens per target call and
search latency; compare depth zero, CPU model drafting and NPU model
drafting with the same target/tokenizer and generation budget. Real model
and hardware measurements are still pending.

Reference: https://openvinotoolkit.github.io/openvino.genai/docs/concepts/optimization-techniques/speculative-decoding/
