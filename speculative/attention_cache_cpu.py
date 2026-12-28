"""Small synthetic causal attention control, not a trained model or benchmark."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


class TinyAttention:
    """Fixed-seed, single-head CPU attention with learned-style positions.

    Synthetic float64 weights reduce numerical ambiguity in correctness tests.
    The full-prefix path is a separate causal computation used as an oracle.
    """
    def __init__(self, vocab_size: int, context_limit: int, width: int = 12,
                 seed: int = 156):
        import torch

        if any(type(n) is not int or n < 1
               for n in (vocab_size, context_limit, width)):
            raise ValueError("Invalid attention dimensions")
        self.vocab_size = vocab_size
        self.context_limit = context_limit
        self.width = width
        generator = torch.Generator(device="cpu").manual_seed(seed)

        def weights(*shape):
            return torch.randn(*shape, generator=generator, dtype=torch.float64,
                               device="cpu") / width ** 0.5

        self._embedding = weights(vocab_size, width)
        self._position = weights(context_limit, width)
        self._q, self._k, self._v = (weights(width, width) for _ in range(3))
        self._out = weights(width, vocab_size)

    def _project(self, tokens: Sequence[int], start: int):
        import torch

        if (not tokens or start + len(tokens) > self.context_limit or
                any(type(t) is not int or not 0 <= t < self.vocab_size
                    for t in tokens)):
            raise ValueError("Invalid token block")
        ids = torch.tensor(tokens, dtype=torch.long, device="cpu")
        x = self._embedding[ids] + self._position[start:start + len(tokens)]
        return x, x @ self._q, x @ self._k, x @ self._v

    def full_logits(self, tokens: Sequence[int]):
        """Recompute all rows, with an explicit triangular causal mask."""
        import torch

        with torch.inference_mode():
            x, q, k, v = self._project(tuple(tokens), 0)
            scores = q @ k.T / self.width ** 0.5
            mask = torch.ones_like(scores, dtype=torch.bool).triu(diagonal=1)
            context = scores.masked_fill(mask, float("-inf")).softmax(-1) @ v
            return (x + context) @ self._out


@dataclass(frozen=True)
class _State:
    keys: object
    values: object
    logits: object


class AttentionCache:
    """Retained K/V and next-token rows implementing IncrementalTarget.

    Appends project only the new tokens. State is published atomically after
    computation; truncation restores the matching logits as well as K/V.
    No eviction, batching across streams, training or device fallback.
    """
    def __init__(self, model: TinyAttention, prefix: Sequence[int]):
        import torch

        self._model = model
        with torch.inference_mode():
            empty = torch.empty((0, model.width), dtype=torch.float64, device="cpu")
            self._state = _State(empty, empty.clone(),
                                 empty.new_empty((0, model.vocab_size)))
            self.append(tuple(prefix))

    @property
    def length(self) -> int:
        return self._state.keys.shape[0]

    def next_logits(self) -> tuple[float, ...]:
        return tuple(self._state.logits[-1].tolist())

    def append(self, tokens: tuple[int, ...]) -> tuple[tuple[float, ...], ...]:
        import torch

        start = self.length
        old = self._state
        with torch.inference_mode():
            x, q, k, v = self._model._project(tokens, start)
            keys = torch.cat((old.keys, k))
            values = torch.cat((old.values, v))
            scores = q @ keys.T / self._model.width ** 0.5
            query_positions = torch.arange(start, start + len(tokens), device="cpu")
            key_positions = torch.arange(len(keys), device="cpu")
            mask = key_positions[None, :] > query_positions[:, None]
            context = scores.masked_fill(mask, float("-inf")).softmax(-1) @ values
            rows = (x + context) @ self._model._out
            new = _State(keys, values, torch.cat((old.logits, rows)))
            result = tuple(tuple(row) for row in rows.tolist())
            self._state = new
            return result

    def truncate(self, length: int) -> None:
        import torch

        if type(length) is not int or not 1 <= length <= self.length:
            raise ValueError("Invalid retained cache length")
        if length == self.length:
            return
        old = self._state
        # Clone to release storage for the discarded speculative suffix.
        with torch.inference_mode():
            self._state = _State(old.keys[:length].clone(),
                                 old.values[:length].clone(),
                                 old.logits[:length].clone())
