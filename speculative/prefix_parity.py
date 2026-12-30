"""Untimed, independent-prefix parity audit for an incremental target.

This checks the supplied prefix and candidate block, not all possible inputs.
It does not establish device placement, real KV-cache reuse, or throughput.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Sequence

from speculative.cached import IncrementalTarget


@dataclass(frozen=True)
class PrefixParity:
    checked_rows: int
    max_abs_error: float
    greedy_agreement: bool
    numerical_agreement: bool

    @property
    def passed(self) -> bool:
        return self.greedy_agreement and self.numerical_agreement


def audit_prefix_parity(
    factory: Callable[[tuple[int, ...]], IncrementalTarget],
    prompt: Sequence[int], candidates: Sequence[int], *,
    vocab_size: int, context_limit: int, atol: float = 0.0, rtol: float = 0.0,
) -> PrefixParity:
    """Compare batched append and rollback to independently initialized prefixes.

    The factory must create fresh, exclusively owned targets with the exact
    requested prefix and the same model configuration. No sampling is used.
    Tolerances are symmetric; greedy ties select the lowest token ID.
    Every rejection position gets a separate full append, direct rollback
    and distinct correction. This diagnostic does quadratic work in the
    block length. Structural or nonfinite evidence raises instead of passing.
    """
    for value in (vocab_size, context_limit):
        if type(value) is not int or value < 1:
            raise ValueError("Invalid vocabulary or context limit")
    if vocab_size < 2:
        raise ValueError("Vocabulary must allow a distinct correction")
    for value in (atol, rtol):
        try:
            valid = (type(value) in (int, float)
                     and math.isfinite(value) and value >= 0)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("Invalid tolerance")
    prompt, candidates = tuple(prompt), tuple(candidates)
    if not prompt or not candidates or len(prompt) + len(candidates) > context_limit:
        raise ValueError("Expected nonempty prompt and candidate block within context")
    if any(type(t) is not int or not 0 <= t < vocab_size
           for t in prompt + candidates):
        raise ValueError("Token outside vocabulary")

    checked = 0
    worst = 0.0
    greedy = numeric = True

    def snapshot(row):
        try:
            result = tuple(float(x) for x in row)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Invalid logit row") from exc
        if len(result) != vocab_size or any(not math.isfinite(x) for x in result):
            raise ValueError("Invalid or non-finite logit row")
        return result

    def verify_length(target, length):
        if type(target.length) is not int or target.length != length:
            raise ValueError("Target length does not match expected prefix")

    def state_at(target, length):
        verify_length(target, length)
        state = snapshot(target.next_logits())
        verify_length(target, length)
        return state

    def fresh(prefix):
        return state_at(factory(prefix), len(prefix))

    def compare(observed, expected):
        nonlocal checked, worst, greedy, numeric
        for a, b in zip(observed, expected):
            error = abs(a - b)
            if not math.isfinite(error):
                raise ValueError("Unrepresentable absolute logit difference")
            worst = max(worst, error)
            numeric = numeric and math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
        greedy = greedy and (
            max(range(vocab_size), key=observed.__getitem__)
            == max(range(vocab_size), key=expected.__getitem__))
        checked += 1

    def append_and_check(target, tokens, expected):
        start = target.length
        rows = tuple(snapshot(row) for row in target.append(tokens))
        if len(rows) != len(tokens):
            raise ValueError("Append returned the wrong number of rows")
        for row, reference in zip(rows, expected):
            compare(row, reference)
        state = state_at(target, start + len(tokens))
        # Tolerances are not transitive. Check both state consistency and
        # direct agreement with a separately initialized target.
        compare(state, rows[-1])
        compare(state, expected[-1])

    references = tuple(fresh(prompt + candidates[:i])
                       for i in range(len(candidates) + 1))
    for retained, rejected in enumerate(candidates):
        # Replaying the whole block matters: consecutive one-token truncations
        # can conceal a broken multi-token KV rollback.
        target = factory(prompt)
        compare(state_at(target, len(prompt)), references[0])
        append_and_check(target, candidates, references[1:])

        prefix = prompt + candidates[:retained]
        target.truncate(len(prefix))
        compare(state_at(target, len(prefix)), references[retained])

        correction = ((rejected + 1) % vocab_size,)
        append_and_check(target, correction, (fresh(prefix + correction),))
    return PrefixParity(checked, worst, greedy, numeric)
