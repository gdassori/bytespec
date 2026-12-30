"""Paired acceptance-pooling ablation on synthetic greedy traces.

The depth-dependent drafter is a deliberate negative control, not a model.
All costs are modeled; no physical accelerator or DRAM is measured.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

from speculative.budget_regime_replay import FORECASTS
from speculative.clairvoyant_bound import minimum_cost
from speculative.exploration import ExplorationController
from speculative.replay import replay
from speculative.stochastic_budget_replay import (
    LENGTH, PERSISTENCES, PROBABILITIES, SEEDS, sample_phases,
)

BUDGETS = (0.0, 0.125, None)


@dataclass(frozen=True)
class SyntheticDrafter:
    """A fixed proposal law that either shares or reverses matches at K=2."""

    depth_dependent: bool

    def propose(self, prefix, depth, remaining):
        token = 3 if self.depth_dependent and depth == 2 else 2
        return (token,) * depth


def compare_case(*, length: int, probability: float, persistence: float,
                 seeds: tuple[int, ...], depth_dependent: bool) -> dict:
    """Compare fresh policies on the same truth and proposal law per seed."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and distinct")
    if type(depth_dependent) is not bool:
        raise ValueError("depth_dependent must be a boolean")
    samples = []
    for seed in seeds:
        phases = sample_phases(length, probability, persistence, seed)
        truth = tuple(token for phase in phases
                      for token in ((2 if phase.favorable else 3),) * phase.length)
        common = dict(
            vocab_size=5, context_limit=length + 1, eos=4,
            max_new_tokens=length, drafter=SyntheticDrafter(depth_dependent),
            forecasts=FORECASTS,
        )
        policies = {}

        def record(label, **policy):
            result = replay((1,), truth, **common, **policy)
            if result.emitted != truth:
                raise RuntimeError(f"Replay diverged for {label}")
            summary = result.summary()
            policies[label] = {
                "modeled_seconds": summary["modeled_seconds"],
                "emitted_tokens": summary["emitted_tokens"],
                "accepted_tokens": summary["accepted_tokens"],
                "probes": summary["exploratory_blocks"],
                "requested_depth_counts": {
                    str(k): summary["requested_depths"].count(k) for k in range(3)
                },
            }

        for k in range(3):
            record(f"fixed_{k}", depth=k)
        for budget in BUDGETS:
            budget_label = "unlimited" if budget is None else str(budget)
            for pooled in (False, True):
                mode = "pooled" if pooled else "isolated"
                record(
                    f"{mode}_{budget_label}",
                    controller=ExplorationController(
                        prior_strength=2, interval=4, window=8,
                        max_probe_cost_ratio=4, probe_budget_fraction=budget,
                        pool_acceptance_depths=pooled,
                    ),
                )
        # The existing hindsight comparator assumes a depth-invariant drafter.
        # It is deliberately not applied to the depth-dependent control.
        bound = None if depth_dependent else minimum_cost(phases).modeled_seconds
        if bound is not None:
            for label, row in policies.items():
                cost = row["modeled_seconds"]
                if cost < bound and not math.isclose(cost, bound, rel_tol=1e-12):
                    raise RuntimeError(f"{label} beat the hindsight bound")
        samples.append({
            "seed": seed,
            "realized_match_fraction_k1": truth.count(2) / length,
            "hindsight_modeled_seconds": bound,
            "policies": policies,
        })

    costs = {
        label: math.fsum(s["policies"][label]["modeled_seconds"] for s in samples)
        for label in samples[0]["policies"]
    }
    baseline = costs["fixed_0"]
    best_fixed = min(costs[f"fixed_{k}"] for k in range(3))
    hindsight = (None if depth_dependent else
                 math.fsum(s["hindsight_modeled_seconds"] for s in samples))
    comparisons = {}
    for budget in BUDGETS:
        label = "unlimited" if budget is None else str(budget)
        isolated, pooled = f"isolated_{label}", f"pooled_{label}"
        differences = [
            s["policies"][pooled]["modeled_seconds"] -
            s["policies"][isolated]["modeled_seconds"]
            for s in samples
        ]
        ties = [math.isclose(s["policies"][pooled]["modeled_seconds"],
                             s["policies"][isolated]["modeled_seconds"],
                             rel_tol=1e-12) for s in samples]
        comparisons[label] = {
            "relative_pooled_cost_change": costs[pooled] / costs[isolated] - 1,
            "pooled_wins": sum(d < 0 and not tie for d, tie in zip(differences, ties)),
            "pooled_losses": sum(d > 0 and not tie for d, tie in zip(differences, ties)),
            "ties": sum(ties),
        }
    return {
        "length": length,
        "probability": probability,
        "persistence": persistence,
        "depth_dependent": depth_dependent,
        "samples": samples,
        "best_fixed_modeled_seconds": best_fixed,
        "hindsight_modeled_seconds": hindsight,
        "comparisons": comparisons,
        "pooled_over_seeds": {
            label: {
                "modeled_seconds": cost,
                "modeled_speedup_vs_k0": baseline / cost,
                "relative_cost_over_best_fixed": cost / best_fixed - 1,
                "relative_cost_over_hindsight": (
                    None if hindsight is None else max(0.0, cost / hindsight - 1)
                ),
                "probes": sum(s["policies"][label]["probes"] for s in samples),
            }
            for label, cost in costs.items()
        },
    }


def main() -> None:
    print(json.dumps({
        "scope": "synthetic greedy trace replay; modeled costs only",
        "cases": [
            compare_case(length=LENGTH, probability=p, persistence=rho,
                         seeds=SEEDS, depth_dependent=dependent)
            for dependent in (False, True)
            for p in PROBABILITIES for rho in PERSISTENCES
        ],
    }, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
