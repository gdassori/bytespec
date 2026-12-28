"""Causal, depth-specific calibration of conditional draft acceptance."""
from dataclasses import replace
from math import isfinite
from typing import Sequence

from speculative.depth import Estimate, Forecast, choose_depth


class AcceptanceCalibration:
    """Use only completed blocks, with a separate instance per drafter/workload.

    Counts are conditioned on both requested depth and reaching the position.
    A short proposal does not supply evidence for its absent positions, and an
    unexamined tail after rejection is not a sequence of additional failures.
    """

    def __init__(self, *, prior_strength: int = 8):
        if type(prior_strength) is not int or not 1 <= prior_strength <= 1_000_000:
            raise ValueError("Prior strength must be an integer in [1, 1000000]")
        self._strength = prior_strength
        self._counts: dict[tuple[int, int], tuple[int, int]] = {}

    def observe(self, depth: int, proposed: int, accepted: int) -> None:
        """Record a completed block; accepted is the matching prefix length."""
        if (any(type(n) is not int for n in (depth, proposed, accepted))
                or not 0 <= accepted <= proposed <= depth):
            raise ValueError("Expected 0 <= accepted <= proposed <= depth")
        reached = min(proposed, accepted + 1)
        for position in range(reached):
            key = (depth, position)
            trials, successes = self._counts.get(key, (0, 0))
            self._counts[key] = (trials + 1, successes + int(position < accepted))

    def counts(self, depth: int) -> tuple[tuple[int, int], ...]:
        """Return immutable (reached, accepted) pairs, ordered by position."""
        if type(depth) is not int or depth < 0:
            raise ValueError("Depth must be a nonnegative integer")
        return tuple(self._counts.get((depth, i), (0, 0)) for i in range(depth))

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
