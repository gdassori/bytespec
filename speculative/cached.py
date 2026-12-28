"""Greedy verification against a transactional incremental target cache."""
from __future__ import annotations

import math
from typing import Protocol, Sequence

from speculative.reference import VerificationResult


class IncrementalTarget(Protocol):
    """Single-stream cache contract; exclusive ownership during verification.

    Length is the number of cached tokens. next_logits predicts the token after
    the current cache. append consumes a block in one call and returns one
    causal next-token row per appended token, in order. truncate restores both
    cache and next-token state to a previously retained prefix, including after
    a partially failed append. Implementations must not evict prefix state.
    """

    @property
    def length(self) -> int: ...
    def next_logits(self) -> Sequence[float]: ...
    def append(self, tokens: tuple[int, ...]) -> Sequence[Sequence[float]]: ...
    def truncate(self, length: int) -> None: ...


def _argmax(row: Sequence[float], vocab_size: int) -> int:
    values = tuple(float(value) for value in row)
    if len(values) != vocab_size or not all(map(math.isfinite, values)):
        raise ValueError("Invalid target logits")
    return max(range(vocab_size), key=values.__getitem__)


def verify_cached_block(
    target: IncrementalTarget, proposed: Sequence[int], *,
    vocab_size: int, context_limit: int, remaining: int, eos: int,
) -> VerificationResult:
    """Commit only emitted tokens, restoring the initial cache on failure.

    One append for a nonempty speculative block and at most one for a
    correction or bonus. The caller must discard the backend if rollback
    itself fails. EOS in the existing prefix is the caller's responsibility.
    """
    for name, value, minimum in (
        ("vocab_size", vocab_size, 1),
        ("context_limit", context_limit, 1),
        ("remaining", remaining, 0),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {name}")
    start = target.length
    if type(start) is not int or not 1 <= start <= context_limit:
        raise ValueError("Invalid cache length")
    proposed = tuple(proposed)
    if any(type(token) is not int or not 0 <= token < vocab_size
           for token in (*proposed, eos)):
        raise ValueError("Token outside vocabulary")
    if eos in proposed[:-1]:
        raise ValueError("Draft must end at EOS")
    budget = min(remaining, context_limit - start)
    if budget == 0:
        return VerificationResult((), 0, None, False)
    proposed = proposed[:budget - 1]

    def append(tokens: tuple[int, ...]) -> tuple[int, ...]:
        before = target.length
        rows = tuple(target.append(tokens))
        if target.length != before + len(tokens) or len(rows) != len(tokens):
            raise ValueError("Incremental target violated append contract")
        return tuple(_argmax(row, vocab_size) for row in rows)

    def truncate(length: int) -> None:
        target.truncate(length)
        if target.length != length:
            raise RuntimeError("Incremental target violated truncate contract")

    try:
        initial = _argmax(target.next_logits(), vocab_size)
        expected = (initial,) + (append(proposed) if proposed else ())
        for index, token in enumerate(proposed):
            if token != expected[index]:
                correction = expected[index]
                truncate(start + index)
                append((correction,))
                return VerificationResult(
                    proposed[:index] + (correction,), index, index, correction == eos
                )
            if token == eos:
                return VerificationResult(proposed, index + 1, None, True)
        bonus = expected[-1]
        append((bonus,))
        return VerificationResult(proposed + (bonus,), len(proposed), None, bonus == eos)
    except Exception:
        try:
            truncate(start)
        except Exception as rollback_error:
            raise RuntimeError("Cache rollback failed; discard backend") from rollback_error
        raise
