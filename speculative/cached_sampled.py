"""Temperature-one sampled verification with transactional target cache state."""
from __future__ import annotations

import math
from random import Random
from typing import Sequence

from speculative.cached import IncrementalTarget
from speculative.reference import VerificationResult, normalize, verify_sampled


def _probabilities(row: Sequence[float], vocab_size: int) -> tuple[float, ...]:
    logits = tuple(float(value) for value in row)
    if len(logits) != vocab_size or not all(map(math.isfinite, logits)):
        raise ValueError("Invalid target logits")
    peak = max(logits)
    return normalize(tuple(math.exp(value - peak) for value in logits))


def verify_cached_sampled_block(
    target: IncrementalTarget, proposed: Sequence[int],
    draft: Sequence[Sequence[float]], rng: Random, *,
    vocab_size: int, context_limit: int, remaining: int, eos: int,
) -> VerificationResult:
    """Commit a sampled block, including correction or bonus, or roll back.

    Draft rows must describe the actual proposal sampling distributions for
    the corresponding causal prefixes in the same vocabulary. Target rows
    are raw finite logits; the desired distribution is their unfiltered
    temperature-one softmax. Other decoding transforms are not supported.
    The RNG and target are exclusively owned during the call. On failure,
    restore the RNG to its state on entry (not before the draft was sampled).
    Discard the backend if cache rollback fails. The existing prefix must
    not already end in EOS.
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
    if len(draft) != len(proposed):
        raise ValueError("Expected K draft distributions")
    q = tuple(normalize(row) for row in draft)
    if any(len(row) != vocab_size for row in q):
        raise ValueError("Draft and target vocabulary sizes differ")
    if any(q[index][token] <= 0 for index, token in enumerate(proposed)):
        raise ValueError("Proposed token has zero draft probability")
    budget = min(remaining, context_limit - start)
    if budget == 0:
        return VerificationResult((), 0, None, False)
    proposed = proposed[:budget - 1]
    q = q[:len(proposed)]

    def append(tokens: tuple[int, ...]) -> tuple[tuple[float, ...], ...]:
        before = target.length
        rows = tuple(target.append(tokens))
        if target.length != before + len(tokens) or len(rows) != len(tokens):
            raise ValueError("Incremental target violated append contract")
        return tuple(_probabilities(row, vocab_size) for row in rows)

    def truncate(length: int) -> None:
        target.truncate(length)
        if target.length != length:
            raise RuntimeError("Incremental target violated truncate contract")

    rng_state = rng.getstate()
    try:
        initial = _probabilities(target.next_logits(), vocab_size)
        p = (initial,) + (append(proposed) if proposed else ())
        result = verify_sampled(proposed, q, p, rng, eos=eos)
        accepted = result.accepted_draft_tokens
        if result.rejected_index is not None:
            truncate(start + accepted)
        if len(result.emitted) > accepted:
            append((result.emitted[-1],))
        if target.length != start + len(result.emitted):
            raise RuntimeError("Incremental target violated commit contract")
        return result
    except Exception:
        rng.setstate(rng_state)
        try:
            truncate(start)
        except Exception as rollback_error:
            raise RuntimeError("Cache rollback failed; discard backend") from rollback_error
        raise
