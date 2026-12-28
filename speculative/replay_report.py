"""Matched, isolated greedy replay comparisons with modeled costs."""
from collections import Counter
from dataclasses import asdict, replace
from math import fsum
from typing import Callable, Sequence

from speculative.depth import Forecast, choose_depth
from speculative.exploration import ExplorationController
from speculative.prompt_lookup import PromptLookupDrafter
from speculative.replay import Drafter, replay
from speculative.trace_manifest import TraceManifest, load_manifest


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

    def factory() -> Drafter:
        return PromptLookupDrafter(vocab_size=manifest.vocab_size,
                                   context_limit=manifest.context_limit,
                                   eos=manifest.eos, max_ngram=max_ngram)

    return _compare(manifest, forecasts, factory,
                    {"kind": "prompt_lookup", "max_ngram": max_ngram},
                    fixed_depths=fixed_depths, prior_strength=prior_strength,
                    interval=interval, max_probe_cost_ratio=max_probe_cost_ratio,
                    window=window, max_zero_accepts=max_zero_accepts,
                    min_speedup=min_speedup)


def compare_drafter(raw: bytes, forecasts: Sequence[Forecast], *,
                    fixed_depths: Sequence[int], drafter_factory: Callable[[], Drafter],
                    drafter_revision: str, drafter_runtime: str,
                    drafter_tokenizer_sha256: str, prior_strength: int = 8,
                    interval: int | None = 8, max_probe_cost_ratio: float = 2.0,
                    window: int | None = None, max_zero_accepts: int | None = None,
                    min_speedup: float = 1.05) -> dict:
    """Replay with an injected greedy drafter, recording declared artifact identity.

    The factory receives no trace or continuation and must return an independent
    drafter (read-only model weights may be shared) for each speculative policy
    and case. The baseline never constructs a drafter. Callers must verify the
    artifact fingerprints and use matching token IDs, EOS and context semantics.
    A factory may execute a model, but the target is replayed, not executed;
    report costs are forecasts, never observed timings or DRAM measurements.
    """
    manifest = load_manifest(raw)
    if drafter_tokenizer_sha256 != manifest.tokenizer_sha256:
        raise ValueError("Drafter and target tokenizer fingerprints must match")
    if any(not isinstance(value, str) or not value.strip() or value != value.strip()
           for value in (drafter_revision, drafter_runtime)):
        raise ValueError("Drafter revision and runtime must be nonempty labels")
    if not callable(drafter_factory):
        raise TypeError("Drafter factory must be callable")
    identity = {"kind": "external", "revision": drafter_revision,
                "runtime": drafter_runtime, "tokenizer_sha256": drafter_tokenizer_sha256}
    return _compare(manifest, forecasts, drafter_factory, identity,
                    fixed_depths=fixed_depths, prior_strength=prior_strength,
                    interval=interval, max_probe_cost_ratio=max_probe_cost_ratio,
                    window=window, max_zero_accepts=max_zero_accepts,
                    min_speedup=min_speedup)


def _compare(manifest: TraceManifest, forecasts: Sequence[Forecast],
             factory: Callable[[], Drafter], identity: dict, *,
             fixed_depths: Sequence[int], prior_strength: int, interval: int | None,
             max_probe_cost_ratio: float, window: int | None,
             max_zero_accepts: int | None, min_speedup: float) -> dict:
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
        # Validate controller settings before invoking any external factory.
        adaptive = ExplorationController(**controller_settings)
        for policy, depth in policies:
            # Request fresh drafter state for every speculative case and policy.
            drafter = factory() if depth != 0 else None
            if depth != 0 and not callable(getattr(drafter, "propose", None)):
                raise TypeError("Drafter factory must return a drafter")
            controller = adaptive if depth is None else None
            result = replay(**manifest.replay_kwargs(case), depth=depth or 0,
                            drafter=drafter,
                            controller=controller, forecasts=priors,
                            min_speedup=min_speedup)
            # Drop this reference before constructing the next model instance.
            del drafter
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
        "drafter": identity,
        "fixed_depths": list(depths),
        "controller": {**controller_settings, "min_speedup": min_speedup},
        "forecasts": [{**asdict(f), "acceptance": list(f.acceptance)} for f in priors],
        "cases": rows,
        "overall": groups,
        "by_workload": by_workload,
    }
