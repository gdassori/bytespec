"""Exact reference verification of one speculative block.

This intentionally simple CPU implementation accepts already computed
conditional probability vectors; it does not run an LLM or accelerate inference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from random import Random
from typing import Sequence


@dataclass(frozen=True)
class VerificationResult:
    emitted: tuple[int, ...]
    accepted_draft_tokens: int
    rejected_index: int | None
    terminated: bool


def normalize(weights: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(value) for value in weights)
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Probability vector must be finite, non-negative and non-empty")
    peak = max(values)
    if peak <= 0:
        raise ValueError("Probability vector has invalid total mass")
    # Scaling by the largest weight prevents overflow in the sum of finite,
    # non-normalized input weights (and handles very small positive weights).
    scaled = tuple(value / peak for value in values)
    total = math.fsum(scaled)
    return tuple(value / total for value in scaled)


def sample(weights: Sequence[float], rng: Random) -> int:
    probabilities = normalize(weights)
    draw = rng.random()
    cumulative = 0.0
    last_positive = 0
    for index, probability in enumerate(probabilities):
        if probability > 0:
            last_positive = index
            cumulative += probability
            if draw < cumulative:
                return index
    # Guard against rounding leaving a tiny gap below 1.0.
    return last_positive


def _validate_target(
    proposed: Sequence[int], target: Sequence[Sequence[float]], eos: int | None,
) -> tuple[tuple[float, ...], ...]:
    if len(target) != len(proposed) + 1:
        raise ValueError("Expected K+1 target distributions for K proposed tokens")
    probabilities = tuple(normalize(row) for row in target)
    vocab = len(probabilities[0])
    if any(len(row) != vocab for row in probabilities):
        raise ValueError("Inconsistent target vocabulary size")
    for token in (*proposed, *((eos,) if eos is not None else ())):
        if not isinstance(token, int) or isinstance(token, bool) or not 0 <= token < vocab:
            raise ValueError("Token outside target vocabulary")
    if eos in proposed[:-1]:
        raise ValueError("Draft must end at EOS")
    return probabilities


def verify_greedy(
    proposed: Sequence[int], target: Sequence[Sequence[float]], *, eos: int | None = None,
) -> VerificationResult:
    """Emit the target argmax on first mismatch, or target bonus after all accepts."""
    p = _validate_target(proposed, target, eos)
    emitted: list[int] = []
    for index, token in enumerate(proposed):
        expected = max(range(len(p[index])), key=p[index].__getitem__)
        if expected != token:
            emitted.append(expected)
            return VerificationResult(tuple(emitted), index, index, expected == eos)
        emitted.append(token)
        if token == eos:
            return VerificationResult(tuple(emitted), index + 1, None, True)
    bonus = max(range(len(p[-1])), key=p[-1].__getitem__)
    emitted.append(bonus)
    return VerificationResult(tuple(emitted), len(proposed), None, bonus == eos)


def verify_sampled(
    proposed: Sequence[int],
    draft: Sequence[Sequence[float]],
    target: Sequence[Sequence[float]],
    rng: Random,
    *,
    eos: int | None = None,
) -> VerificationResult:
    """Exact rejection sampling (up to floating-point arithmetic).

    Contract: proposal i was sampled from draft[i] conditioned on the accepted
    prefix plus proposed[:i]. target[i] is the desired next-token distribution
    for that same prefix. target[K] is the bonus distribution after the full
    proposal block. All distributions must already incorporate the intended
    decoding transforms, and use an identical vocabulary/tokenizer.

    On rejection, sample from normalized max(p-q, 0), not p alone. Later
    speculative distributions become stale and are discarded.
    """
    p = _validate_target(proposed, target, eos)
    if len(draft) != len(proposed):
        raise ValueError("Expected K draft distributions")
    q = tuple(normalize(row) for row in draft)
    if any(len(row) != len(p[0]) for row in q):
        raise ValueError("Draft and target vocabulary sizes differ")
    if any(q[index][token] <= 0 for index, token in enumerate(proposed)):
        raise ValueError("Proposed token has zero draft probability")

    emitted: list[int] = []
    for i, token in enumerate(proposed):
        # q > 0 was checked above; avoid overflow when p >= q.
        ratio = 1.0 if p[i][token] >= q[i][token] else p[i][token] / q[i][token]
        if rng.random() < ratio:
            emitted.append(token)
            if token == eos:
                return VerificationResult(tuple(emitted), i + 1, None, True)
            continue
        residual = tuple(max(a - b, 0.0) for a, b in zip(p[i], q[i], strict=True))
        replacement = sample(residual, rng)
        emitted.append(replacement)
        return VerificationResult(tuple(emitted), i, i, replacement == eos)
    bonus = sample(p[-1], rng)
    emitted.append(bonus)
    return VerificationResult(tuple(emitted), len(proposed), None, bonus == eos)
