"""Causal, depth-specific calibration of conditional draft acceptance."""
from collections import deque
from dataclasses import replace
from math import isfinite
from typing import Sequence

from speculative.depth import Estimate, Forecast, choose_depth


class AcceptanceCalibration:
    """Use only completed blocks, with a separate instance per drafter/workload.

    Counts are conditioned on both requested depth and reaching the position.
    A short proposal does not supply evidence for its absent positions, and an
    unexamined tail after rejection is not a sequence of additional failures.
    An optional window retains the most recent nonempty blocks per depth.
    Opt-in pooling assumes the conditional match law at each position is
    shared across requested depths. Its window is global, not per depth.
    """

    def __init__(self, *, prior_strength: int = 8, window: int | None = None,
                 pool_depths: bool = False):
        if type(prior_strength) is not int or not 1 <= prior_strength <= 1_000_000:
            raise ValueError("Prior strength must be an integer in [1, 1000000]")
        if window is not None and (type(window) is not int or window < 1):
            raise ValueError("Window must be a positive integer or None")
        if type(pool_depths) is not bool:
            raise ValueError("pool_depths must be a boolean")
        self._pool_depths = pool_depths
        self._strength = prior_strength
        self._window = window
        self._history: dict[int, deque[tuple[int, int]]] = {}
        self._counts: dict[tuple[int, int], tuple[int, int]] = {}

    def _adjust(self, depth: int, proposed: int, accepted: int, delta: int) -> None:
        reached = min(proposed, accepted + 1)
        for position in range(reached):
            key = (depth, position)
            trials, successes = self._counts.get(key, (0, 0))
            if trials + delta == 0:
                del self._counts[key]
            else:
                self._counts[key] = (trials + delta,
                                     successes + delta * int(position < accepted))

    def observe(self, depth: int, proposed: int, accepted: int) -> None:
        """Record a completed block; accepted is the matching prefix length."""
        if (any(type(n) is not int for n in (depth, proposed, accepted))
                or not 0 <= accepted <= proposed <= depth):
            raise ValueError("Expected 0 <= accepted <= proposed <= depth")
        if proposed == 0:
            return
        # Depth zero has no observations and can safely serve as the pooled key.
        key = 0 if self._pool_depths else depth
        if self._window is not None:
            history = self._history.setdefault(key, deque())
            if len(history) == self._window:
                old_proposed, old_accepted = history.popleft()
                self._adjust(key, old_proposed, old_accepted, -1)
            history.append((proposed, accepted))
        self._adjust(key, proposed, accepted, 1)

    def counts(self, depth: int) -> tuple[tuple[int, int], ...]:
        """Return immutable (reached, accepted) pairs, ordered by position.

        In pooled mode these are shared counts truncated to the requested depth."""
        if type(depth) is not int or depth < 0:
            raise ValueError("Depth must be a nonnegative integer")
        key = 0 if self._pool_depths else depth
        return tuple(self._counts.get((key, i), (0, 0)) for i in range(depth))

    def calibrate(self, prior: Forecast) -> Forecast:
        """Shrink empirical conditional probabilities toward the supplied prior."""
        probabilities = []
        for p, (trials, successes) in zip(prior.acceptance, self.counts(prior.depth), strict=True):
            if not isfinite(p) or not 0 <= p <= 1:
                raise ValueError("Prior probabilities must be finite and in [0, 1]")
            probabilities.append(p if trials == 0 else
                                 (successes + self._strength * p) / (trials + self._strength))
        return replace(prior, acceptance=tuple(probabilities))

    def choose(self, priors: Sequence[Forecast], *, remaining_tokens: int,
               min_speedup: float = 1.05) -> Estimate:
        """Choose before drafting; this method never records an observation."""
        return choose_depth([self.calibrate(f) for f in priors],
                            remaining_tokens=remaining_tokens, min_speedup=min_speedup)
