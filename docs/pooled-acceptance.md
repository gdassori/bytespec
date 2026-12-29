# Optional cross-depth acceptance pooling

The default controller estimates conditional acceptance separately for each
requested depth. Set `ExplorationController(pool_acceptance_depths=True)`
only when the drafter's conditional match law at a position can reasonably be
treated as shared across requested depths. For a prefix-invariant drafter this
can reduce sparse evidence at untried depths, although policy-dependent context
selection can still bias the estimates.

A completed nonempty block contributes one reached trial per examined position,
including the first rejection, and one success per accepted position. Unexamined
tails, absent proposals, aborted blocks and K=0 contribute no acceptance
evidence. With a finite window, pooling retains the last nonempty blocks across
all depths; without pooling the existing per-depth window is unchanged.
Forecast priors and cost estimates remain depth-specific, as do expert-cost
observations and zero-acceptance streaks.

Pooling cannot discover a favorable regime from K=0 without some actual draft
observations. It may hurt if requesting a longer draft changes the proposal
law or selects different contexts. This change is opt-in and does not establish
a speedup, measured DRAM traffic or NPU feasibility.

Run the deterministic controls with:

```sh
python3 -m unittest discover -s tests -p test_pooled_acceptance.py -v
python3 -m unittest discover -s tests -v
```
