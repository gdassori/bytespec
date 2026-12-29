"""Small synthetic causal attention control, not a trained model or benchmark."""
from __future__ import annotations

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

    def _readout(self, hidden):
        return hidden @ self._out

    def full_logits(self, tokens: Sequence[int]):
        """Recompute all rows, with an explicit triangular causal mask."""
        import torch

        with torch.inference_mode():
            x, q, k, v = self._project(tuple(tokens), 0)
            scores = q @ k.T / self.width ** 0.5
            mask = torch.ones_like(scores, dtype=torch.bool).triu(diagonal=1)
            context = scores.masked_fill(mask, float("-inf")).softmax(-1) @ v
            return self._readout(x + context)


class AttentionCache:
    """Fixed-capacity CPU cache implementing IncrementalTarget.

    The logical length is the publication boundary. Append may overwrite
    unused slots but never the retained prefix; failed appends leave its
    length unchanged. Truncate only moves the boundary. Discarded slots
    are not zeroed and are never read by subsequent attention.
    This synthetic control retains every logit row for rollback.
    """

    def __init__(self, model: TinyAttention, prefix: Sequence[int]):
        import torch

        self._model = model
        self._length = 0
        with torch.inference_mode():
            self._keys = torch.empty((model.context_limit, model.width),
                                     dtype=torch.float64, device="cpu")
            self._values = torch.empty_like(self._keys)
            self._logits = self._keys.new_empty(
                (model.context_limit, model.vocab_size))
            self.append(tuple(prefix))

    @property
    def length(self) -> int:
        return self._length

    def next_logits(self) -> tuple[float, ...]:
        return tuple(self._logits[self._length - 1].tolist())

    def _readout(self, hidden):
        return self._model._readout(hidden)

    def append(self, tokens: tuple[int, ...]) -> tuple[tuple[float, ...], ...]:
        import torch

        start = self._length
        end = start + len(tokens)
        with torch.inference_mode():
            x, q, k, v = self._model._project(tokens, start)
            self._keys[start:end].copy_(k)
            self._values[start:end].copy_(v)
            scores = q @ self._keys[:end].T / self._model.width ** 0.5
            query_positions = torch.arange(start, end, device="cpu")
            key_positions = torch.arange(end, device="cpu")
            mask = key_positions[None, :] > query_positions[:, None]
            context = scores.masked_fill(mask, float("-inf")).softmax(-1)
            rows = self._readout(x + context @ self._values[:end])
            self._logits[start:end].copy_(rows)
            result = tuple(tuple(row) for row in rows.tolist())
            self._length = end
            return result

    def truncate(self, length: int) -> None:
        if type(length) is not int or not 1 <= length <= self._length:
            raise ValueError("Invalid retained cache length")
        self._length = length
