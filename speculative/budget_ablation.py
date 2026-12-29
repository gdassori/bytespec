"""Matched probe-credit ablation on fresh synthetic CPU MoE cases."""
from __future__ import annotations

import json

from speculative.exploration_ablation import REGIMES, _paired

# Frozen before running; distinct from the original sensitivity/ablation seeds.
BUDGET_SEEDS = (202611, 202612, 202613, 202614)
TREATMENTS = ((None, None), (4, None), (4, 0.0), (4, 0.125), (4, 0.5), (4, 1.0))


def budget_ablation(draft_rate_scale: float, fixed_time_scale: float, *,
                    seeds=BUDGET_SEEDS):
    """Compare gross-credit budgets with no-probe and unlimited controls."""
    report = _paired(draft_rate_scale, fixed_time_scale, seeds, TREATMENTS)
    for row, (_, budget) in zip(report["treatments"], TREATMENTS):
        row["probe_budget_fraction"] = budget
    return report


def main():
    import torch

    torch.set_num_threads(1)
    report = {
        "scope": "synthetic CPU tensors; modeled serial costs; no hardware timing or DRAM",
        "torch_version": torch.__version__,
        "seeds": BUDGET_SEEDS,
        "regimes": [budget_ablation(draft, fixed) for draft, fixed in REGIMES],
    }
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
