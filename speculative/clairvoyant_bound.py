"""Clairvoyant lower bound for synthetic constant-drafter greedy replay.

This is an offline comparator, not a deployable depth policy. It sees every
future match and assumes the same fixed per-request modeled costs as replay.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

from speculative.budget_regime_replay import FORECASTS, Phase, compare_scenario
from speculative.depth import evaluate
from speculative.stochastic_budget_replay import (
    LENGTH, PERSISTENCES, PROBABILITIES, SEEDS, sample_phases,
)


@dataclass(frozen=True)
class Bound:
    modeled_seconds: float
    depths: tuple[int, ...]
    offsets: tuple[int, ...]


def minimum_cost(phases: tuple[Phase, ...]) -> Bound:
    """Find a minimum-cost path through the known synthetic match trace.

    A block advances by its accepted prefix plus one correction or bonus.
    The final block reserves one target slot, as in greedy replay.
    """
    if not phases or any(type(p.length) is not int or p.length < 1
                         or type(p.favorable) is not bool for p in phases):
        raise ValueError("Expected nonempty phases with positive integer lengths")
    matches = tuple(p.favorable for p in phases for _ in range(p.length))
    n = len(matches)
    costs = {f.depth: evaluate(f).seconds for f in FORECASTS}
    best = [0.0] * (n + 1)
    choices = [(0, 0)] * n
    for offset in range(n - 1, -1, -1):
        candidates = []
        for k, cost in costs.items():
            if k >= n - offset:
                continue
            accepted = 0
            while accepted < k and matches[offset + accepted]:
                accepted += 1
            next_offset = offset + accepted + 1
            candidates.append((cost + best[next_offset], k, next_offset))
        best[offset], k, next_offset = min(candidates)
        choices[offset] = (k, next_offset)
    depths, offsets = [], []
    offset = 0
    while offset < n:
        offsets.append(offset)
        k, offset = choices[offset]
        depths.append(k)
    # Use a stable sum over the selected path for reporting.
    return Bound(math.fsum(costs[k] for k in depths), tuple(depths), tuple(offsets))


def compare_case(*, length: int, probability: float, persistence: float,
                 seeds: tuple[int, ...]) -> dict:
    """Pool paired costs, including the hindsight bound, over the same seeds."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and distinct")
    bounds = []
    costs: dict[str, list[float]] = {}
    for seed in seeds:
        phases = sample_phases(length, probability, persistence, seed)
        bound = minimum_cost(phases).modeled_seconds
        bounds.append(bound)
        for label, row in compare_scenario(phases).items():
            cost = row["summary"]["modeled_seconds"]
            if cost < bound and not math.isclose(cost, bound, rel_tol=1e-12):
                raise RuntimeError(f"Policy {label} beat the hindsight bound")
            costs.setdefault(label, []).append(cost)
    optimum = math.fsum(bounds)
    baseline = math.fsum(costs["fixed_0"])
    return {
        "probability": probability,
        "persistence": persistence,
        "length": length,
        "seeds": seeds,
        "hindsight_modeled_seconds": optimum,
        "hindsight_speedup_vs_k0": baseline / optimum,
        "policies": {
            label: {
                "modeled_seconds": total,
                "modeled_speedup_vs_k0": baseline / total,
                "relative_cost_over_hindsight": max(0.0, total / optimum - 1),
            }
            for label, values in costs.items()
            for total in (math.fsum(values),)
        },
    }


def main() -> None:
    print(json.dumps({
        "scope": "clairvoyant bound for synthetic constant-drafter traces; modeled costs only",
        "cases": [
            compare_case(length=LENGTH, probability=p, persistence=rho, seeds=SEEDS)
            for p in PROBABILITIES for rho in PERSISTENCES
        ],
    }, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
