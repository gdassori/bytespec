"""Matched synthetic CPU MoE policy comparison; costs are modeled, not timed."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from math import isfinite
from typing import Sequence

from speculative.attention_cache_cpu import TinyAttention
from speculative.depth import Forecast, evaluate
from speculative.exploration import ExplorationController
from speculative.moe_attention_cpu import MoEAttentionCache, TinyMoEAttention

DEPTHS = (0, 1, 2, 3, 4)
# Frozen evaluation cases, not selected using comparison outcomes.
EVALUATION_SEEDS = (202601, 202602, 202603, 202604)
VOCAB = 31
EOS = VOCAB - 1
PROMPT = (2, 4, 6)
BUDGET = 48


@dataclass(frozen=True)
class PolicyResult:
    policy: str
    emitted: tuple[int, ...]
    blocks: int
    proposed: int
    accepted: int
    depth_counts: dict[int, int]
    probes: int
    union_expert_bytes: int
    unshared_expert_bytes: int
    modeled_draft_bytes: int
    modeled_other_bytes: int
    modeled_seconds: float
    ideal_pooled_expert_bytes: int
    verification_passes: int

    @property
    def logical_expert_bytes_per_token(self) -> float:
        return self.union_expert_bytes / len(self.emitted)


def _priors(model: TinyMoEAttention) -> tuple[Forecast, ...]:
    # Explicit illustrative assumptions, identical across policies and cases.
    # No measured bandwidth, draft bytes, shared traffic or transfer latency.
    sizes = model.expert_sizes()
    unit = next(iter(sizes.values()))
    return tuple(
        Forecast((0.7,) * k, k * unit // 2,
                 (model.top_k if k == 0 else
                  min(len(sizes), model.top_k * k) + model.top_k) * unit,
                 unit, 1e-6, 1e9, 1e9, 1e9)
        for k in DEPTHS
    )


def _draft(model: TinyAttention, prefix: tuple[int, ...], depth: int) -> tuple[int, ...]:
    proposed: list[int] = []
    for _ in range(depth):
        token = int(model.full_logits(prefix + tuple(proposed))[-1].argmax().item())
        proposed.append(token)
        if token == EOS:
            break
    return tuple(proposed)


def _oracle(model: TinyMoEAttention) -> tuple[int, ...]:
    emitted: list[int] = []
    for _ in range(BUDGET):
        token = int(model.full_logits(PROMPT + tuple(emitted))[-1].argmax().item())
        emitted.append(token)
        if token == EOS:
            break
    return tuple(emitted)


def _run(model: TinyMoEAttention, drafter: TinyAttention, priors: Sequence[Forecast],
         fixed: int | None, calibrate_cost: bool = False, *,
         probe_interval: int | None = 4,
         probe_budget_fraction: float | None = None) -> PolicyResult:
    cache = MoEAttentionCache(model, PROMPT)
    controller = None if fixed is not None else ExplorationController(
        interval=probe_interval, max_probe_cost_ratio=4.0, window=8,
        expert_cost_window=8 if calibrate_cost else None,
        probe_budget_fraction=probe_budget_fraction)
    label = (f"fixed_{fixed}" if fixed is not None else
             "adaptive_expert" if calibrate_cost else "adaptive_acceptance")
    emitted: tuple[int, ...] = ()
    counts = dict.fromkeys(DEPTHS, 0)
    blocks = proposed_count = accepted = union = unshared = draft_bytes = other = 0
    seconds = 0.0
    pooled = passes = 0
    while len(emitted) < BUDGET:
        remaining = BUDGET - len(emitted)
        if controller is None:
            depth = min(fixed, remaining - 1)
        else:
            depth = controller.choose(priors, remaining_tokens=remaining).estimate.depth
        prior = priors[depth]
        try:
            proposal = _draft(drafter, PROMPT + emitted, depth)
            trace = cache.verify_with_traffic(proposal, remaining=remaining, eos=EOS)
            result = trace.result
            if not result.emitted:
                raise RuntimeError("Verifier made no progress")
            # Charge all proposed tokens, including rejected work. Other byte
            # estimates apply once to the whole block, not to each pass.
            traffic = trace.modeled_traffic(
                nonexpert_bytes=prior.other_bytes,
                drafter_bytes=priors[len(proposal)].draft_bytes)
        except Exception:
            if controller is not None:
                controller.abort()
            raise
        if controller is not None:
            controller.observe(
                proposed=len(proposal), accepted=result.accepted_draft_tokens,
                observed_expert_bytes=traffic.cold_pass_expert_bytes
                if calibrate_cost and not result.terminated else None)
        # Cross-pass pooling is diagnostic only, never a controller observation.
        union += traffic.cold_pass_expert_bytes
        unshared += traffic.pooled.unshared_expert_bytes
        pooled += traffic.pooled.union_expert_bytes
        passes += len(traffic.passes)
        draft_bytes += traffic.pooled.drafter_bytes
        other += traffic.pooled.nonexpert_bytes
        seconds += (prior.fixed_seconds
                    + traffic.pooled.drafter_bytes / prior.draft_bytes_per_second
                    + traffic.cold_pass_expert_bytes / prior.expert_bytes_per_second
                    + traffic.pooled.nonexpert_bytes / prior.other_bytes_per_second)
        blocks += 1
        counts[depth] += 1
        proposed_count += len(proposal)
        accepted += result.accepted_draft_tokens
        emitted += result.emitted
        if cache.length != len(PROMPT) + len(emitted):
            raise RuntimeError("Cache length diverged from committed tokens")
        if result.terminated:
            break
    return PolicyResult(label, emitted, blocks, proposed_count, accepted, counts,
                        controller.exploratory_blocks if controller else 0,
                        union, unshared, draft_bytes, other, seconds, pooled, passes)


def compare_case(seed: int, *, correlated: bool, draft_rate_scale: float = 1.0,
                 fixed_time_scale: float = 1.0,
                 probe_interval: int | None = 4,
                 probe_budget_fraction: float | None = None) -> dict:
    """Compare fresh policies on the same target, prompt and deterministic drafter.

    A correlated dense drafter shares the target's base attention weights but
    omits its routed layer. The independent control uses a different seed.
    Neither is trained. No oracle output is supplied to any policy or drafter.
    """
    if probe_interval is not None and (type(probe_interval) is not int or probe_interval < 2):
        raise ValueError("Probe interval must be an integer >= 2 or None")
    if probe_budget_fraction is not None:
        ExplorationController(probe_budget_fraction=probe_budget_fraction)
    context = len(PROMPT) + BUDGET
    model = TinyMoEAttention(VOCAB, context, seed=seed)
    drafter = TinyAttention(VOCAB, context, seed=seed if correlated else seed + 1000)
    for scale in (draft_rate_scale, fixed_time_scale):
        if not isfinite(scale) or scale <= 0:
            raise ValueError("Cost scales must be finite and positive")
    priors = tuple(replace(prior,
                          draft_bytes_per_second=prior.draft_bytes_per_second * draft_rate_scale,
                          fixed_seconds=prior.fixed_seconds * fixed_time_scale)
                   for prior in _priors(model))
    for prior in priors:
        evaluate(prior)
    expected = _oracle(model)
    results = [_run(model, drafter, priors, k) for k in DEPTHS]
    results.extend(_run(model, drafter, priors, None, enabled, probe_interval=probe_interval,
                        probe_budget_fraction=probe_budget_fraction)
                   for enabled in (False, True))
    if any(result.emitted != expected for result in results):
        raise RuntimeError("Policy output differs from full-prefix greedy oracle")
    return {
        "seed": seed,
        "correlated_drafter": correlated,
        "priors": [asdict(prior) for prior in priors],
        "results": [
            dict(asdict(result),
                 logical_expert_bytes_per_token=result.logical_expert_bytes_per_token,
                 modeled_seconds_per_token=result.modeled_seconds / len(result.emitted))
            for result in results
        ],
    }


def main() -> None:
    import torch

    torch.set_num_threads(1)
    report = {
        "scope": "synthetic CPU tensor execution; modeled costs; not DRAM/NPU measurements",
        "torch_version": torch.__version__,
        "prompt": PROMPT,
        "budget": BUDGET,
        "eos": EOS,
        "cases": [compare_case(seed, correlated=correlated)
                  for seed in EVALUATION_SEEDS for correlated in (True, False)],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
