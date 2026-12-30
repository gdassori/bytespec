"""Logical MoE weight costs across separate target evaluation passes."""
from dataclasses import dataclass
from typing import Mapping, Sequence

from speculative.traffic import BlockTraffic, LayerTraffic, account_block, account_routes


@dataclass(frozen=True)
class VerificationTraffic:
    """Separate cold-pass costs from an ideal cross-pass reuse scenario.

    Neither scenario is a measurement or physical bound on DRAM traffic.
    The pooled block accounts for emitted tokens and other estimated costs
    once, regardless of the number of passes.
    """

    passes: tuple[tuple[LayerTraffic, ...], ...]
    pooled: BlockTraffic

    @property
    def cold_pass_expert_bytes(self) -> int:
        return sum(layer.union_bytes for layers in self.passes for layer in layers)

    @property
    def cold_pass_modeled_bytes(self) -> int:
        return self.cold_pass_expert_bytes + self.pooled.nonexpert_bytes + self.pooled.drafter_bytes

    @property
    def cold_pass_bytes_per_emitted_token(self) -> float:
        return self.cold_pass_modeled_bytes / self.pooled.emitted_tokens

    @property
    def cold_pass_bytes_per_accepted_token(self) -> float | None:
        accepted = self.pooled.accepted_draft_tokens
        return self.cold_pass_modeled_bytes / accepted if accepted else None


def account_verification_passes(
    passes: Sequence[Mapping[int, Sequence[Sequence[int]]]],
    expert_sizes: Mapping[int, Mapping[int, int]],
    *, emitted_tokens: int, accepted_draft_tokens: int,
    nonexpert_bytes: int, drafter_bytes: int,
) -> VerificationTraffic:
    """Account for all evaluated routes, including rejected and correction work.

    Passes are chronological nonempty evaluations with identical layer sets.
    Each pass may evaluate a different number of positions. Cold-pass reuse
    is limited to a single pass, whereas the pooled scenario assumes ideal
    reuse even across passes. Other byte estimates cover the whole verification.
    """
    if not passes:
        raise ValueError("At least one evaluation pass is required")
    stats = []
    merged: dict[int, list[Sequence[int]]] = {layer: [] for layer in expert_sizes}
    for routes in passes:
        # Validate before concatenating: otherwise mismatched layer lengths
        # in different passes could cancel out in the pooled report.
        stats.append(account_routes(routes, expert_sizes))
        for layer, rows in routes.items():
            merged[layer].extend(rows)
    pooled = account_block(merged, expert_sizes, emitted_tokens=emitted_tokens,
                           accepted_draft_tokens=accepted_draft_tokens,
                           nonexpert_bytes=nonexpert_bytes, drafter_bytes=drafter_bytes)
    return VerificationTraffic(tuple(stats), pooled)


def aggregate_cold_pass_bytes_per_emitted(blocks: Sequence[VerificationTraffic]) -> float:
    """Aggregate independent verification blocks with token-weighted costs."""
    if not blocks:
        raise ValueError("At least one verification block is required")
    return (sum(block.cold_pass_modeled_bytes for block in blocks)
            / sum(block.pooled.emitted_tokens for block in blocks))
