"""Paired exploration ablation on synthetic CPU tensors with modeled costs."""
from __future__ import annotations

import json

from speculative.compare_cpu_moe import EVALUATION_SEEDS, compare_case
from speculative.cost_sensitivity import summarize_cases

INTERVALS = (None, 4, 8)
REGIMES = ((1.0, 1.0), (4.0, 100.0))
ADAPTIVE = ("adaptive_acceptance", "adaptive_expert")


def ablation(draft_rate_scale: float, fixed_time_scale: float, *, seeds=EVALUATION_SEEDS):
    """Repeat complete causal runs, comparing matched cases to no exploration."""
    return _paired(draft_rate_scale, fixed_time_scale, seeds,
                   ((interval, None) for interval in INTERVALS))


def _paired(draft_rate_scale, fixed_time_scale, seeds, treatments):
    seeds = tuple(seeds)
    controls = {}
    summaries = []
    for index, (interval, budget) in enumerate(treatments):
        cases = [compare_case(seed, correlated=correlated,
                              draft_rate_scale=draft_rate_scale,
                              fixed_time_scale=fixed_time_scale,
                              probe_interval=interval, probe_budget_fraction=budget)
                 for seed in seeds for correlated in (True, False)]
        totals = summarize_cases(cases)
        comparisons = []
        for case in cases:
            key = (case["seed"], case["correlated_drafter"])
            rows = {row["policy"]: row for row in case["results"]}
            if index == 0:
                if interval is not None:
                    raise ValueError("First treatment must disable exploration")
                controls[key] = rows
            reference = controls[key]
            for name, row in rows.items():
                if row["emitted"] != reference[name]["emitted"]:
                    raise RuntimeError("Unmatched tokens across exploration treatments")
                if name.startswith("fixed_") and row != reference[name]:
                    raise RuntimeError("Exploration changed a fixed policy")
                if (interval is None or budget == 0) and row["probes"]:
                    raise RuntimeError("Unexpected probe in disabled treatment")
                if budget == 0 and row != reference[name]:
                    raise RuntimeError("Zero budget changed the no-probe control")
            for name in ADAPTIVE:
                row, control = rows[name], reference[name]
                comparisons.append({
                    "seed": key[0], "correlated_drafter": key[1],
                    "policy": name, "tokens": len(row["emitted"]),
                    "probes": row["probes"], "proposed": row["proposed"],
                    "accepted": row["accepted"],
                    "modeled_seconds": row["modeled_seconds"],
                    "no_probe_modeled_seconds": control["modeled_seconds"],
                    "modeled_delta_seconds": row["modeled_seconds"] - control["modeled_seconds"],
                })
        summaries.append({
            "probe_interval": interval, "policies": totals, "comparisons": comparisons,
            **({"probe_budget_fraction": budget} if budget is not None else {}),
            "adaptive_totals": {
                name: {
                    "probes": sum(row["probes"] for row in comparisons if row["policy"] == name),
                    "modeled_delta_seconds": sum(row["modeled_delta_seconds"]
                                                 for row in comparisons if row["policy"] == name),
                } for name in ADAPTIVE
            },
        })
    return {"draft_rate_scale": draft_rate_scale, "fixed_time_scale": fixed_time_scale,
            "treatments": summaries}


def main():
    import torch

    torch.set_num_threads(1)
    report = {
        "scope": "synthetic CPU tensors; modeled serial costs; no hardware timing or DRAM",
        "torch_version": torch.__version__,
        "seeds": EVALUATION_SEEDS,
        "regimes": [ablation(draft, fixed) for draft, fixed in REGIMES],
    }
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
