"""Controlled cost sensitivity; CPU tensors are real, all costs are modeled."""
from __future__ import annotations

import json
from itertools import product
from math import isfinite

from speculative.compare_cpu_moe import EVALUATION_SEEDS, compare_case

DRAFT_RATE_SCALES = (0.25, 1.0, 4.0)
FIXED_TIME_SCALES = (1.0, 10.0, 100.0)


def summarize_cases(cases):
    """Aggregate matched token counts; retain per-case wins and losses."""
    if not cases:
        raise ValueError("At least one matched case is required")
    totals = {}
    seen = set()
    for case in cases:
        key = (case["seed"], case["correlated_drafter"])
        if key in seen:
            raise ValueError("Duplicate case")
        seen.add(key)
        rows = {r["policy"]: r for r in case["results"]}
        if len(rows) != len(case["results"]) or "fixed_0" not in rows:
            raise ValueError("Unique policies and baseline required")
        if totals and set(rows) != set(totals):
            raise ValueError("Policy sets differ across cases")
        baseline = rows["fixed_0"]
        for name, row in rows.items():
            if row["emitted"] != baseline["emitted"] or not row["emitted"]:
                raise ValueError("Unmatched tokens")
            tally = totals.setdefault(name, dict(tokens=0, modeled_seconds=0.0,
                                                 wins=0, ties=0, losses=0))
            tally["tokens"] += len(row["emitted"])
            cost = row["modeled_seconds"]
            reference = baseline["modeled_seconds"]
            if not all(isfinite(value) and value > 0 for value in (cost, reference)):
                raise ValueError("Modeled costs must be finite and positive")
            # Relative tolerance avoids numerical noise at equal modeled cost.
            delta = cost - reference
            outcome = "ties" if abs(delta) <= 1e-12 * reference else (
                "wins" if delta < 0 else "losses")
            tally[outcome] += 1
            tally["modeled_seconds"] += cost
    for tally in totals.values():
        tally["modeled_seconds_per_token"] = tally["modeled_seconds"] / tally["tokens"]
        tally["modeled_speedup_vs_baseline"] = (
            totals["fixed_0"]["modeled_seconds"] / tally["modeled_seconds"])
    return totals


def scenario(draft_rate_scale, fixed_time_scale, *, seeds=EVALUATION_SEEDS):
    # Rerun every policy with fresh state, not post-hoc adaptive trace repricing.
    cases = [compare_case(seed, correlated=correlated,
                          draft_rate_scale=draft_rate_scale,
                          fixed_time_scale=fixed_time_scale)
             for seed in seeds for correlated in (True, False)]
    return dict(draft_rate_scale=draft_rate_scale, fixed_time_scale=fixed_time_scale,
                case_count=len(cases), policies=summarize_cases(cases))


def main():
    import torch

    torch.set_num_threads(1)
    report = {
        "scope": "synthetic CPU tensor execution; modeled serial costs; not hardware timings or DRAM",
        "torch_version": torch.__version__,
        "seeds": EVALUATION_SEEDS,
        "scenarios": [scenario(draft, fixed)
                      for draft, fixed in product(DRAFT_RATE_SCALES, FIXED_TIME_SCALES)],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
