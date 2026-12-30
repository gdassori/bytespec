"""Serial greedy generation using a drafter and an incremental target."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from speculative.cached import IncrementalTarget, verify_cached_block
from speculative.reference import VerificationResult
from speculative.replay import Drafter


@dataclass(frozen=True)
class GenerationBlock:
    offset: int
    requested_depth: int
    proposed: tuple[int, ...]
    verification: VerificationResult


@dataclass(frozen=True)
class CachedGeneration:
    blocks: tuple[GenerationBlock, ...]
    terminated: bool

    @property
    def emitted(self) -> tuple[int, ...]:
        return tuple(t for b in self.blocks for t in b.verification.emitted)


def generate_cached(
    target: IncrementalTarget, prompt: Sequence[int], *,
    depth: int, vocab_size: int, context_limit: int, max_new_tokens: int,
    eos: int, drafter: Drafter | None = None,
) -> CachedGeneration:
    """Run serial greedy speculation, or depth-zero target-only decoding.

    The caller must initialize the exclusively owned cache with exactly the
    prompt tokens and ensure matching token semantics across both models.
    A drafter must consume the supplied committed prefix, not retain rejected
    proposals. If a block fails, restore the target to the original prompt;
    external drafter state is not rolled back. Discard the target if rollback
    fails. A prompt ending in EOS is already terminated.
    """
    for name, value, minimum in (
        ("depth", depth, 0), ("vocab_size", vocab_size, 1),
        ("context_limit", context_limit, 1), ("max_new_tokens", max_new_tokens, 0),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {name}")
    prefix = tuple(prompt)
    start = len(prefix)
    if not 1 <= start <= context_limit:
        raise ValueError("Invalid prompt length")
    if any(type(t) is not int or not 0 <= t < vocab_size for t in (*prefix, eos)):
        raise ValueError("Token outside vocabulary")
    if type(target.length) is not int or target.length != start:
        raise ValueError("Cache length does not match prompt")
    if depth and drafter is None:
        raise ValueError("Positive depth requires a drafter")

    budget = min(max_new_tokens, context_limit - start)
    blocks: list[GenerationBlock] = []
    terminated = prefix[-1] == eos
    try:
        while not terminated and len(prefix) - start < budget:
            offset = len(prefix) - start
            remaining = budget - offset
            k = min(depth, remaining - 1)
            proposed = tuple(drafter.propose(prefix, k, remaining)) if k else ()
            if len(proposed) > k:
                raise ValueError("Drafter exceeded requested depth")
            result = verify_cached_block(
                target, proposed, vocab_size=vocab_size,
                context_limit=context_limit, remaining=remaining, eos=eos,
            )
            if not result.emitted or len(result.emitted) > remaining:
                raise RuntimeError("Verifier violated generation budget")
            prefix += result.emitted
            if target.length != len(prefix):
                raise RuntimeError("Cache length does not match committed prefix")
            blocks.append(GenerationBlock(offset, k, proposed, result))
            terminated = result.terminated
    except BaseException:
        try:
            target.truncate(start)
            if target.length != start:
                raise RuntimeError("Incremental target violated truncate contract")
        except BaseException as rollback_error:
            raise RuntimeError("Generation rollback failed; discard backend") from rollback_error
        raise
    return CachedGeneration(tuple(blocks), terminated)
