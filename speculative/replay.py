"""Greedy acceptance replay against a previously recorded target continuation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


class Drafter(Protocol):
    def propose(self, prefix: Sequence[int], depth: int, remaining: int) -> Sequence[int]: ...


@dataclass(frozen=True)
class Block:
    offset: int
    proposed: tuple[int, ...]
    accepted: int
    emitted: tuple[int, ...]

    @property
    def rejected(self) -> bool:
        return self.accepted < len(self.proposed)


@dataclass(frozen=True)
class Replay:
    blocks: tuple[Block, ...]

    @property
    def emitted(self) -> tuple[int, ...]:
        return tuple(token for block in self.blocks for token in block.emitted)

    def summary(self) -> dict:
        proposed = sum(len(b.proposed) for b in self.blocks)
        accepted = sum(b.accepted for b in self.blocks)
        emitted = sum(len(b.emitted) for b in self.blocks)
        width = max((len(b.proposed) for b in self.blocks), default=0)
        positions = []
        for i in range(width):
            reached = sum(len(b.proposed) > i and b.accepted >= i for b in self.blocks)
            matched = sum(b.accepted > i for b in self.blocks)
            positions.append({"position": i + 1, "reached": reached, "accepted": matched})
        return {
            "metric_kind": "offline_greedy_trace_replay",
            "emitted_tokens": emitted,
            "proposed_tokens": proposed,
            "accepted_tokens": accepted,
            "discarded_proposals": proposed - accepted,
            "rejected_blocks": sum(b.rejected for b in self.blocks),
            "verification_blocks": len(self.blocks),
            "tokens_per_block": emitted / len(self.blocks) if self.blocks else None,
            "acceptance_fraction": accepted / proposed if proposed else None,
            "conditional_positions": positions,
        }


def replay(prompt: Sequence[int], continuation: Sequence[int], *, depth: int,
           vocab_size: int, context_limit: int, eos: int, max_new_tokens: int,
           drafter: Drafter | None = None) -> Replay:
    """Replay a fixed greedy trace; never query target logits or infer hardware speed.

    The trace is assumed to come from sequential greedy decoding with identical
    token IDs and settings. Only the accepted prefix is supplied to the drafter.
    A mismatch consumes one target token and discards all later proposals.
    The declared generation budget, not the trace length, governs drafting.
    """
    if (type(vocab_size) is not int or vocab_size < 1 or
            type(context_limit) is not int or context_limit < 2 or
            type(eos) is not int or not 0 <= eos < vocab_size or
            type(depth) is not int or depth < 0 or
            type(max_new_tokens) is not int or max_new_tokens < 0):
        raise ValueError("Invalid replay configuration")
    if depth and drafter is None:
        raise ValueError("Positive depth requires a drafter")
    prefix, truth = tuple(prompt), tuple(continuation)

    def validate(tokens: Sequence[int]) -> None:
        if any(type(t) is not int or not 0 <= t < vocab_size for t in tokens):
            raise ValueError("Invalid token ID")

    validate(prefix)
    validate(truth)
    if not prefix or len(prefix) + len(truth) > context_limit or eos in truth[:-1]:
        raise ValueError("Invalid trace length or EOS placement")
    budget = min(max_new_tokens, context_limit - len(prefix))
    if len(truth) > budget or (len(truth) < budget and (not truth or truth[-1] != eos)):
        raise ValueError("Trace must exhaust the declared budget or end at EOS")
    blocks = []
    offset = 0
    while offset < len(truth):
        remaining = budget - offset
        committed = prefix + truth[:offset]
        k = min(depth, remaining - 1, context_limit - len(committed) - 1)
        proposed = tuple(drafter.propose(committed, k, remaining)) if k and drafter is not None else ()
        validate(proposed)
        if len(proposed) > k or eos in proposed[:-1]:
            raise ValueError("Drafter violated proposal budget or EOS contract")
        accepted = 0
        for token in proposed:
            if token != truth[offset + accepted]:
                break
            accepted += 1
        # A target correction or bonus always fits because one slot was reserved.
        # An accepted EOS ends the block without a bonus.
        ended = accepted > 0 and proposed[accepted - 1] == eos
        count = accepted if ended else accepted + 1
        emitted = truth[offset:offset + count]
        blocks.append(Block(offset, proposed, accepted, emitted))
        offset += count
    return Replay(tuple(blocks))
