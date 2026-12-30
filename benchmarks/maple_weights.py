"""Offline Maple K=1 projection weight estimates. No timing or DRAM counters."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from speculative.traffic import account_routes

# Maple Preview dimensions and pinned GGML block layouts, see docs/maple.md.
LAYERS, EXPERTS, TOP_K = 24, 256, 8
HIDDEN, INNER, VOCAB = 2048, 512, 151936
HEADS, KV_HEADS, HEAD_DIM = 16, 4, 128
BLOCK_BYTES = {"TQ1_0": 54, "TQ2_0": 66}
HEAD_BYTES = VOCAB * (HIDDEN // 256) * 144  # Q4_K
EXPERT_BLOCKS = 3 * INNER * HIDDEN // 256  # gate, up and down
ATTENTION_BLOCKS = LAYERS * 2 * (HEADS + KV_HEADS) * HEAD_DIM * HIDDEN // 256


def pair_budget(
    variant: str,
    routes: Mapping[int, Sequence[Sequence[int]]],
    *,
    reuse_head: bool,
    reuse_attention: bool,
    extra_pair_bytes: int = 0,
) -> dict:
    """Charge both evaluated rows, including rejected work, with expert union reuse.

    The threshold is the acceptance probability for equal projection bytes
    per emitted token. Above it, the modeled pair uses fewer bytes. Assumes
    one correction or bonus slot and no early stop or truncated final block.
    """
    if type(extra_pair_bytes) is not int or extra_pair_bytes < 0:
        raise ValueError("Expected a nonnegative integer cost in bytes")
    if type(reuse_head) is not bool or type(reuse_attention) is not bool:
        raise ValueError("Specify both dense reuse assumptions as booleans")
    if variant not in BLOCK_BYTES:
        raise ValueError("Expected a Maple TQ1_0 or TQ2_0 variant")
    if routes.keys() != set(range(LAYERS)) or any(
        len(rows) != 2 or any(len(row) != TOP_K for row in rows)
        for rows in routes.values()
    ):
        raise ValueError("Expected two top-8 selections in every Maple layer")

    block = BLOCK_BYTES[variant]
    expert = EXPERT_BLOCKS * block
    sizes = dict.fromkeys(range(EXPERTS), expert)
    layers = account_routes(routes, dict.fromkeys(range(LAYERS), sizes))
    union = sum(layer.union_bytes for layer in layers)
    active = LAYERS * TOP_K * expert
    attention = ATTENTION_BLOCKS * block
    single = HEAD_BYTES + attention + active
    pair_head = HEAD_BYTES if reuse_head else 2 * HEAD_BYTES
    pair_attention = attention if reuse_attention else 2 * attention
    pair = pair_head + pair_attention + union + extra_pair_bytes
    return {
        "variant": variant,
        "reuse_head": reuse_head,
        "reuse_attention": reuse_attention,
        "shared_assignments": sum(layer.assignments - layer.unique_experts for layer in layers),
        "single_head_bytes": HEAD_BYTES,
        "single_attention_bytes": attention,
        "single_expert_bytes": active,
        "single_bytes": single,
        "pair_expert_union_bytes": union,
        "extra_pair_bytes": extra_pair_bytes,
        "pair_bytes": pair,
        "acceptance_break_even": (pair - single) / single,
    }


def scenarios():
    """Use controlled routes only. These are not observed Maple selections."""
    for shared in (0, TOP_K // 2, TOP_K):
        rows = (range(TOP_K), range(TOP_K - shared, 2 * TOP_K - shared))
        routes = dict.fromkeys(range(LAYERS), rows)
        for variant in BLOCK_BYTES:
            for head in (False, True):
                for attention in (False, True):
                    yield pair_budget(variant, routes, reuse_head=head, reuse_attention=attention)


if __name__ == "__main__":
    print(json.dumps({"metric": "modeled_projection_bytes", "routes": "synthetic",
                      "scenarios": list(scenarios())}, indent=2))
