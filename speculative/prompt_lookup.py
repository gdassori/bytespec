"""Deterministic, model-free greedy proposals from committed token history."""
from __future__ import annotations

from typing import Sequence


class PromptLookupDrafter:
    """Longest suffix match, with the most recent occurrence breaking ties."""

    def __init__(self, *, vocab_size: int, context_limit: int, eos: int,
                 max_ngram: int = 4):
        if type(vocab_size) is not int or vocab_size <= 0:
            raise ValueError("Invalid vocabulary size")
        if type(context_limit) is not int or context_limit < 2:
            raise ValueError("Invalid context limit")
        if type(max_ngram) is not int or max_ngram < 1:
            raise ValueError("Invalid n-gram limit")
        if type(eos) is not int or not 0 <= eos < vocab_size:
            raise ValueError("Invalid EOS ID")
        self.vocab_size = vocab_size
        self.context_limit = context_limit
        self.eos = eos
        self.max_ngram = max_ngram

    def propose(self, prefix: Sequence[int], depth: int, remaining: int) -> tuple[int, ...]:
        """Read only committed history and reserve one slot for target correction/bonus."""
        history = tuple(prefix)
        size = len(history)
        if not 1 <= size <= self.context_limit:
            raise ValueError("Invalid prefix length")
        if any(type(t) is not int or not 0 <= t < self.vocab_size for t in history):
            raise ValueError("Invalid token ID")
        if type(depth) is not int or type(remaining) is not int or min(depth, remaining) < 0:
            raise ValueError("Invalid generation budget")
        k = min(depth, max(0, remaining - 1), max(0, self.context_limit - size - 1))
        if not k:
            return ()
        for n in range(min(self.max_ngram, size - 1), 0, -1):
            suffix = history[-n:]
            # Exclude the suffix itself; earlier overlapping matches are valid.
            for end in range(size - 1, n - 1, -1):
                if history[end - n:end] != suffix:
                    continue
                candidate = history[end:end + k]
                if self.eos in candidate:
                    candidate = candidate[:candidate.index(self.eos) + 1]
                return candidate
        return ()
