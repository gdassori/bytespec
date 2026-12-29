# Synthetic hindsight lower bound

Run `python -m speculative.clairvoyant_bound` from the repository root.
Run `python -m unittest discover -s tests -p 'test_clairvoyant_bound.py' -v`
for focused controls.

For the constant-drafter binary match traces used in the stochastic replay,
let `a(i,k)` be the length of the matching prefix of a depth-k proposal
starting at offset i. A block emits a(i,k)+1 tokens and incurs the entire
modeled cost c(k), even on rejection. Reserve one target token at the end.
The recurrence is D(n)=0 and
D(i)=min over legal k of [c(k)+D(i+a(i,k)+1)].
The chosen path is reconstructed with deterministic depth tie-breaking.
This considers every possible sequence of legal depths under the frozen
cost assumptions; it is not restricted to online controller decisions.

The report pairs the existing nine policies with the hindsight optimum
on each of the same stationary and bursty traces. It pools costs over
identical seeds before calculating speedups and relative excess cost.
Relative excess cost is policy cost divided by optimum cost minus one.

The comparator sees future matches and is intentionally unattainable in
general. It is not a proposed online policy, not a bound for arbitrary
drafters or EOS-containing traces, and not a measurement of CPU, NPU, or
DRAM performance. Costs are illustrative serialized logical costs.
The result only quantifies modeled headroom under these synthetic
assumptions. No production controller defaults are changed.
