"""Bounded, causal exploration of alternative speculative depths."""
from dataclasses import dataclass
from math import isfinite
from typing import Sequence

from speculative.calibration import AcceptanceCalibration
from speculative.depth import Estimate, Forecast, choose_depth, evaluate


@dataclass(frozen=True)
class Decision:
    estimate: Estimate
    preferred_depth: int
    exploratory: bool


class ExplorationController:
    """One in-flight block; periodic probes with a modeled block-cost ceiling.

    Use a separate instance for each drafter/model/workload stratum. A choice
    is made before drafting, then completed with actual acceptance counts or
    aborted without evidence. Only completed blocks advance the cadence.
    An optional zero-acceptance streak limit excludes a depth from normal
    selection until a bounded probe accepts at least one token.
    """

    def __init__(self, *, prior_strength: int = 8, interval: int | None = 8,
                 max_probe_cost_ratio: float = 2.0, window: int | None = None,
                 max_zero_accepts: int | None = None):
        if interval is not None and (type(interval) is not int or interval < 2):
            raise ValueError("Probe interval must be an integer >= 2 or None")
        if (isinstance(max_probe_cost_ratio, bool) or
                not isfinite(max_probe_cost_ratio) or max_probe_cost_ratio < 1):
            raise ValueError("Probe cost ratio must be finite and at least one")
        if max_zero_accepts is not None and (type(max_zero_accepts) is not int
                                             or max_zero_accepts < 1):
            raise ValueError("Maximum zero accepts must be a positive integer or None")
        self._max_zero_accepts = max_zero_accepts
        self._zero_streak: dict[int, int] = {}
        self._calibration = AcceptanceCalibration(prior_strength=prior_strength, window=window)
        self._interval = interval
        self._max_ratio = max_probe_cost_ratio
        self._completed = 0
        self._probes = 0
        self._last_probe_depth = 0
        self._pending: Decision | None = None

    @property
    def completed_blocks(self) -> int:
        return self._completed

    @property
    def exploratory_blocks(self) -> int:
        return self._probes

    def counts(self, depth: int) -> tuple[tuple[int, int], ...]:
        return self._calibration.counts(depth)

    def choose(self, priors: Sequence[Forecast], *, remaining_tokens: int,
               min_speedup: float = 1.05) -> Decision:
        """Select a normal or exploratory depth without using current outcomes."""
        if self._pending is not None:
            raise RuntimeError("Complete or abort the pending block before choosing")
        forecasts = [self._calibration.calibrate(f) for f in priors]
        preferred = choose_depth(forecasts, remaining_tokens=remaining_tokens,
                                 min_speedup=min_speedup)
        # Validate all forecasts above, even those excluded from exploitation.
        if self._max_zero_accepts is not None and self._zero_streak.get(
                preferred.depth, 0) >= self._max_zero_accepts:
            preferred = choose_depth(
                [f for f in forecasts
                 if self._zero_streak.get(f.depth, 0) < self._max_zero_accepts],
                remaining_tokens=remaining_tokens, min_speedup=min_speedup)
        decision = Decision(preferred, preferred.depth, False)
        if self._interval is not None and (self._completed + 1) % self._interval == 0:
            estimates = [evaluate(f) for f in forecasts]
            baseline = next(e for e in estimates if e.depth == 0)
            alternatives = sorted(
                (e for e in estimates
                 if 0 < e.depth < remaining_tokens and e.depth != preferred.depth
                 and e.seconds / baseline.seconds <= self._max_ratio),
                key=lambda e: e.depth,
            )
            if alternatives:
                probe = next((e for e in alternatives if e.depth > self._last_probe_depth),
                             alternatives[0])
                decision = Decision(probe, preferred.depth, True)
        self._pending = decision
        return decision

    def observe(self, *, proposed: int, accepted: int) -> None:
        """Complete the outstanding block, including short or empty proposals."""
        decision = self._pending
        if decision is None:
            raise RuntimeError("No pending block")
        # Validation happens before any cadence or cursor state changes.
        self._calibration.observe(decision.estimate.depth, proposed, accepted)
        if self._max_zero_accepts is not None and proposed:
            depth = decision.estimate.depth
            if accepted:
                self._zero_streak.pop(depth, None)
            else:
                self._zero_streak[depth] = min(
                    self._max_zero_accepts, self._zero_streak.get(depth, 0) + 1)
        self._completed += 1
        if decision.exploratory:
            self._probes += 1
            self._last_probe_depth = decision.estimate.depth
        self._pending = None

    def abort(self) -> None:
        """Discard an unsuccessful execution without recording acceptance evidence."""
        if self._pending is None:
            raise RuntimeError("No pending block")
        self._pending = None
