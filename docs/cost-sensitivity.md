# Synthetic policy cost sensitivity

Run `OMP_NUM_THREADS=1 python -m speculative.cost_sensitivity` in the
CPU numeric environment. The experiment crosses draft effective-rate scales
0.25, 1, 4 with fixed block-time scales 1, 10, 100. All other prior costs,
seeds, prompt, and token budget remain unchanged.

Each scenario reruns all seven policies from fresh state for all eight
matched cases. Adaptive decisions use the scaled costs before selection,
not retrospectively repriced traces. The report aggregates modeled seconds
and emitted tokens across cases and compares each policy to the matched
depth-zero baseline. Wins, ties and losses are counted per case. Speedup is
the ratio of total modeled baseline seconds to total modeled policy seconds.

These are deliberately broad hypothetical cost regimes, not calibrated
255H hardware values. The model serializes all stages and excludes physical
DRAM counters, contention, overlap and trained-model quality. Higher fixed
block overhead is applied to baseline and speculative blocks alike.
The experiment diagnoses sensitivity, not a held-out policy advantage.
The existing CPU numeric workflow records the full sensitivity summary.
