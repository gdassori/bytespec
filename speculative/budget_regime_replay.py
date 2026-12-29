"""Synthetic acceptance-drift replay; all costs are modeled, not measured."""
from __future__ import annotations

import json
from dataclasses import dataclass

from speculative.depth import Forecast
from speculative.exploration import ExplorationController
from speculative.replay import Replay, replay

# Frozen illustrative assumptions, not fitted to the evaluation traces.
FORECASTS = (
    Forecast((), 0, 100, 0, 0, 100, 100, 100),
    Forecast((0.1,), 0, 115, 0, 0, 100, 100, 100),
    Forecast((0.1, 0.1), 0, 130, 0, 0, 100, 100, 100),
)
BUDGETS = (None, 0.0, 0.125, 0.5, 1.0)


@dataclass(frozen=True)
class Phase:
    length: int
    favorable: bool


SCENARIOS = {
    "poor_to_good": (Phase(80, False), Phase(160, True)),
    "good_to_poor": (Phase(120, True), Phase(120, False)),
    "alternating": (Phase(60, False), Phase(60, True)) * 3,
    "always_poor": (Phase(240, False),),
    "always_good": (Phase(240, True),),
}


class ConstantDrafter:
    """The proposal never depends on the future target or phase."""

    def propose(self, prefix, depth, remaining):
        return (2,) * depth


def _phase_metrics(result: Replay, phases: tuple[Phase, ...]) -> list[dict]:
    # Attribute a whole block to the phase in which it starts, including
    # a boundary-crossing block. Do not pretend to know its per-token cost.
    assert result.decisions is not None
    rows = []
    total_tokens = sum(p.length for p in phases)
    start = 0
    for phase in phases:
        end = start + phase.length
        pairs = [(block, decision) for block, decision in
                 zip(result.blocks, result.decisions, strict=True)
                 if start <= block.offset < end]
        matching = next((block.offset - start for block, decision in pairs
                         if not decision.exploratory and
                         block.offset < total_tokens - 1 and
                         (decision.estimate.depth > 0) == phase.favorable), None)
        rows.append({
            "start": start,
            "end": end,
            "favorable": phase.favorable,
            "blocks_started": len(pairs),
            "tokens_emitted_by_blocks_started": sum(len(b.emitted) for b, _ in pairs),
            "probes": sum(d.exploratory for _, d in pairs),
            "accepted": sum(b.accepted for b, _ in pairs),
            "modeled_seconds": sum(d.estimate.seconds for _, d in pairs),
            "first_matching_normal_decision_delay_tokens": matching,
        })
        start = end
    return rows


def compare_scenario(phases: tuple[Phase, ...]) -> dict:
    """Compare policies with fresh state on the same artificial target trace."""
    if not phases or any(type(p.length) is not int or p.length < 1
                         or type(p.favorable) is not bool for p in phases):
        raise ValueError("Expected nonempty phases with positive integer lengths")
    truth = tuple(token for p in phases
                  for token in ((2 if p.favorable else 3),) * p.length)
    common = dict(vocab_size=5, context_limit=len(truth) + 1, eos=4,
                  max_new_tokens=len(truth), drafter=ConstantDrafter(),
                  forecasts=FORECASTS)
    rows = {}

    def record(label: str, result: Replay) -> None:
        if result.emitted != truth:
            raise RuntimeError("Replay diverged from target continuation")
        summary = result.summary()
        rows[label] = {
            "summary": summary,
            "phases": _phase_metrics(result, phases),
        }

    for k in range(3):
        record(f"fixed_{k}", replay((1,), truth, depth=k, **common))
    for label, interval, fraction in [
        ("adaptive_disabled", None, None),
        *[(f"adaptive_{'unlimited' if f is None else f}", 4, f) for f in BUDGETS],
    ]:
        controller = ExplorationController(prior_strength=2, interval=interval,
                                           window=8, max_probe_cost_ratio=4,
                                           probe_budget_fraction=fraction)
        record(label, replay((1,), truth, controller=controller, **common))
    baseline = rows["fixed_0"]["summary"]["modeled_seconds"]
    for row in rows.values():
        row["modeled_speedup_vs_k0"] = baseline / row["summary"]["modeled_seconds"]
    return rows


def main() -> None:
    report = {
        "scope": "deterministic synthetic greedy traces; modeled costs only",
        "scenarios": {name: compare_scenario(phases)
                      for name, phases in SCENARIOS.items()},
    }
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
