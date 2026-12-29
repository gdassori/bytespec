"""Cold-block expert weight accounting, not measured DRAM traffic."""
from dataclasses import dataclass
from typing import Mapping, Sequence


def _integer(value: int, minimum: int, name: str) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class LayerTraffic:
    layer: int
    routed_positions: int
    assignments: int
    unique_experts: int
    unshared_bytes: int
    union_bytes: int


@dataclass(frozen=True)
class BlockTraffic:
    layers: tuple[LayerTraffic, ...]
    emitted_tokens: int
    accepted_draft_tokens: int
    nonexpert_bytes: int
    drafter_bytes: int

    @property
    def unshared_expert_bytes(self) -> int:
        return sum(layer.unshared_bytes for layer in self.layers)

    @property
    def union_expert_bytes(self) -> int:
        return sum(layer.union_bytes for layer in self.layers)

    @property
    def modeled_bytes(self) -> int:
        return self.union_expert_bytes + self.nonexpert_bytes + self.drafter_bytes

    @property
    def bytes_per_emitted_token(self) -> float:
        return self.modeled_bytes / self.emitted_tokens

    @property
    def bytes_per_accepted_token(self) -> float | None:
        if self.accepted_draft_tokens == 0:
            return None
        return self.modeled_bytes / self.accepted_draft_tokens


def account_routes(
    routes: Mapping[int, Sequence[Sequence[int]]],
    expert_sizes: Mapping[int, Mapping[int, int]],
) -> tuple[LayerTraffic, ...]:
    """Compute logical expert-weight numerators for one evaluation pass.

    No token emission is implied: a pass may contain rejected positions or
    be followed by a separate correction pass. Expert IDs are layer-local.
    """
    if not routes or routes.keys() != expert_sizes.keys():
        raise ValueError("Expected identical nonempty layer sets")
    for layer in (*routes, *expert_sizes):
        _integer(layer, 0, "layer")
    stats = []
    positions = None
    for layer in sorted(routes):
        rows = routes[layer]
        if not rows or (positions is not None and len(rows) != positions):
            raise ValueError("Layers must cover the same nonzero position count")
        positions = len(rows)
        sizes = expert_sizes[layer]
        for expert, size in sizes.items():
            _integer(expert, 0, "expert")
            _integer(size, 1, "expert size")
        seen: set[int] = set()
        assignments = unshared = 0
        for row in rows:
            if not row:
                raise ValueError("Each routed position needs at least one expert")
            unique: set[int] = set()
            for expert in row:
                _integer(expert, 0, "expert")
                if expert not in sizes or expert in unique:
                    raise ValueError("Unknown or duplicate expert in position")
                unique.add(expert)
                unshared += sizes[expert]
            assignments += len(unique)
            seen.update(unique)
        stats.append(LayerTraffic(layer, positions, assignments, len(seen),
                                  unshared, sum(sizes[e] for e in seen)))
    return tuple(stats)


def account_block(
    routes: Mapping[int, Sequence[Sequence[int]]],
    expert_sizes: Mapping[int, Mapping[int, int]],
    *, emitted_tokens: int, accepted_draft_tokens: int,
    nonexpert_bytes: int, drafter_bytes: int,
) -> BlockTraffic:
    """Account for every routed position, including rejected speculative work.

    Each layer has the same number of evaluated positions. Expert IDs are
    local to a layer. Sizes include packed weights and quantization metadata.
    Union cost assumes a cold block and one complete read per unique expert;
    unshared cost assumes one complete read per assignment. Neither is a
    bound on actual DRAM traffic. Other costs are caller-supplied estimates
    for the entire block, not per token. No target routes are modified.
    """
    _integer(emitted_tokens, 1, "emitted_tokens")
    _integer(accepted_draft_tokens, 0, "accepted_draft_tokens")
    _integer(nonexpert_bytes, 0, "nonexpert_bytes")
    _integer(drafter_bytes, 0, "drafter_bytes")
    if accepted_draft_tokens > emitted_tokens:
        raise ValueError("Accepted tokens exceed emitted tokens")
    stats = account_routes(routes, expert_sizes)
    return BlockTraffic(stats, emitted_tokens, accepted_draft_tokens,
                        nonexpert_bytes, drafter_bytes)


def aggregate_bytes_per_emitted(blocks: Sequence[BlockTraffic]) -> float:
    """Weight blocks by emitted tokens, not by the number of blocks."""
    if not blocks:
        raise ValueError("At least one block is required")
    return sum(b.modeled_bytes for b in blocks) / sum(b.emitted_tokens for b in blocks)
