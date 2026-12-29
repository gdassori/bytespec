"""Paired synthetic greedy replays with stationary and bursty matches.

All timing and byte costs are modeled; no hardware is exercised.
"""
from __future__ import annotations

import json
import math
import random
from itertools import groupby

from speculative.budget_regime_replay import Phase, compare_scenario

SEEDS = tuple(range(8))
PROBABILITIES = (0.2, 0.5, 0.8)
PERSISTENCES = (0.0, 0.85)
LENGTH = 240


def sample_phases(length: int, probability: float, persistence: float,
                  seed: int) -> tuple[Phase, ...]:
    """Sample a stationary binary Markov chain and run-length encode it.

    With probability persistence, retain the previous state; otherwise
    redraw a Bernoulli(probability) match. The initial state is stationary.
    Consume two draws per transition regardless of the previous state.
    """
    if type(length) is not int or length < 1:
        raise ValueError("length must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    for value in (probability, persistence):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("probability and persistence must be in [0, 1]")
    rng = random.Random(seed)
    match = rng.random() < probability
    matches = [match]
    for _ in range(length - 1):
        retain = rng.random() < persistence
        fresh = rng.random() < probability
        match = match if retain else fresh
        matches.append(match)
    return tuple(Phase(sum(1 for _ in run), state)
                 for state, run in groupby(matches))


def compare_samples(*, length: int, probability: float, persistence: float,
                    seeds: tuple[int, ...]) -> dict:
    """Compare every policy on identical traces, pooling costs over seeds."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and distinct")
    samples = []
    for seed in seeds:
        phases = sample_phases(length, probability, persistence, seed)
        comparison = compare_scenario(phases)
        samples.append({
            "seed": seed,
            "realized_match_fraction": sum(p.length for p in phases if p.favorable) / length,
            "transitions": len(phases) - 1,
            "policies": {
                name: {
                    "modeled_seconds": row["summary"]["modeled_seconds"],
                    "probes": row["summary"]["exploratory_blocks"],
                    "accepted_tokens": row["summary"]["accepted_tokens"],
                    "emitted_tokens": row["summary"]["emitted_tokens"],
                    "modeled_speedup_vs_k0": row["modeled_speedup_vs_k0"],
                }
                for name, row in comparison.items()
            },
        })
    labels = samples[0]["policies"]
    baseline = math.fsum(s["policies"]["fixed_0"]["modeled_seconds"] for s in samples)
    pooled = {}
    for label in labels:
        runs = [s["policies"][label] for s in samples]
        cost = math.fsum(r["modeled_seconds"] for r in runs)
        pooled[label] = {
            "modeled_seconds": cost,
            "modeled_speedup_vs_k0": baseline / cost,
            "min_seed_speedup": min(r["modeled_speedup_vs_k0"] for r in runs),
            "max_seed_speedup": max(r["modeled_speedup_vs_k0"] for r in runs),
            "probes": sum(r["probes"] for r in runs),
            "emitted_tokens": sum(r["emitted_tokens"] for r in runs),
        }
    return {
        "probability": probability,
        "persistence": persistence,
        "length": length,
        "samples": samples,
        "pooled": pooled,
    }


def main() -> None:
    report = {
        "scope": "synthetic stationary binary greedy match traces; modeled costs only",
        "cases": [
            compare_samples(length=LENGTH, probability=p, persistence=rho, seeds=SEEDS)
            for p in PROBABILITIES for rho in PERSISTENCES
        ],
    }
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
