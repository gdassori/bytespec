"""Matched, isolated prompt-lookup replay comparisons with modeled costs."""
from collections import Counter
from dataclasses import asdict, replace
from math import fsum
from typing import Sequence

from speculative.depth import Forecast, choose_depth
from speculative.exploration import ExplorationController
from speculative.prompt_lookup import PromptLookupDrafter
from speculative.replay import replay
from speculative.trace_manifest import load_manifest


_COUNT_FIELDS = (
    "emitted_tokens", "proposed_tokens", "accepted_tokens", "discarded_proposals",
    "rejected_blocks", "verification_blocks", "exploratory_blocks",
    "modeled_logical_bytes",
)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _aggregate(rows: Sequence[dict]) -> dict:
    """Pool counts before dividing; never average per-case rates."""
    totals = {key: sum(row[key] for row in rows) for key in _COUNT_FIELDS}
    seconds = fsum(row["modeled_seconds"] for row in rows)
    reached, accepted, depths = Counter(), Counter(), Counter()
    for row in rows:
        depths.update(row["requested_depths"])
        for position in row["conditional_positions"]:
            index = position["position"]
            reached[index] += position["reached"]
            accepted[index] += position["accepted"]
    emitted = totals["emitted_tokens"]
    return {
        "cases": len(rows),
        **totals,
        "modeled_seconds": seconds,
        "modeled_seconds_per_token": _ratio(seconds, emitted),
        "modeled_logical_bytes_per_token": _ratio(totals["modeled_logical_bytes"], emitted),
        "tokens_per_block": _ratio(emitted, totals["verification_blocks"]),
        "acceptance_fraction": _ratio(totals["accepted_tokens"], totals["proposed_tokens"]),
        "conditional_positions": [
            {"position": i, "reached": reached[i], "accepted": accepted[i]}
            for i in sorted(reached)
        ],
        "requested_depth_counts": [
            {"depth": k, "blocks": depths[k]} for k in sorted(depths)
        ],
    }


def compare_prompt_lookup(raw: bytes, forecasts: Sequence[Forecast], *,
                          fixed_depths: Sequence[int], max_ngram: int = 4,
                          prior_strength: int = 8, interval: int | None = 8,
                          max_probe_cost_ratio: float = 2.0, window: int | None = None,
                          max_zero_accepts: int | None = None,
                          min_speedup: float = 1.05) -> dict:
    """Compare baseline, fixed depths and adaptive prompt lookup on one manifest.

    This is offline replay, not an inference timing benchmark. Forecasts are
    supplied before evaluation and shared across cases; calibration is reset
    for every case. The caller must calibrate costs and priors independently
    of the evaluation data. Only committed history reaches the drafter.
    """
    manifest = load_manifest(raw)
    depths = tuple(fixed_depths)
    if not depths or any(type(k) is not int or k <= 0 for k in depths):
        raise ValueError("Fixed depths must be positive integers")
    if len(set(depths)) != len(depths):
        raise ValueError("Fixed depths must be unique")
    depths = tuple(sorted(depths))
    priors = tuple(sorted((replace(f, acceptance=tuple(f.acceptance)) for f in forecasts),
                          key=lambda f: f.depth))
    choose_depth(priors, remaining_tokens=1, min_speedup=min_speedup)
    if sum(f.depth <= depths[-1] for f in priors) != depths[-1] + 1:
        raise ValueError("Missing forecast for a fixed or budget-clipped depth")
    controller_settings = dict(prior_strength=prior_strength, interval=interval,
                               max_probe_cost_ratio=max_probe_cost_ratio, window=window,
                               max_zero_accepts=max_zero_accepts)
    policies = [("baseline", 0), *((f"fixed_{k}", k) for k in depths), ("adaptive", None)]
    rows = []
    for case in manifest.cases:
        for policy, depth in policies:
            # Never reuse a controller, drafter or its mutable state across cases.
            drafter = PromptLookupDrafter(vocab_size=manifest.vocab_size,
                                          context_limit=manifest.context_limit,
                                          eos=manifest.eos, max_ngram=max_ngram)
            controller = (ExplorationController(**controller_settings)
                          if depth is None else None)
            result = replay(**manifest.replay_kwargs(case), depth=depth or 0,
                            drafter=drafter if depth != 0 else None,
                            controller=controller, forecasts=priors,
                            min_speedup=min_speedup)
            if result.emitted != case.continuation:
                raise RuntimeError(f"Replay diverged for {case.id} ({policy})")
            rows.append({"case_id": case.id, "workload": case.workload,
                         "policy": policy, **result.summary()})
    workloads = sorted({case.workload for case in manifest.cases})
    groups = {policy: _aggregate([r for r in rows if r["policy"] == policy])
              for policy, _ in policies}
    by_workload = {
        workload: {policy: _aggregate([r for r in rows if r["policy"] == policy
                                       and r["workload"] == workload])
                   for policy, _ in policies}
        for workload in workloads
    }
    return {
        "version": 1,
        "metric_kind": "offline_greedy_trace_replay_modeled_costs",
        "manifest_sha256": manifest.source_sha256,
        "provenance": manifest.provenance,
        "target_revision": manifest.target_revision,
        "tokenizer_sha256": manifest.tokenizer_sha256,
        "runtime": manifest.runtime,
        "drafter": {"kind": "prompt_lookup", "max_ngram": max_ngram},
        "fixed_depths": list(depths),
        "controller": {**controller_settings, "min_speedup": min_speedup},
        "forecasts": [{**asdict(f), "acceptance": list(f.acceptance)} for f in priors],
        "cases": rows,
        "overall": groups,
        "by_workload": by_workload,
    }
