"""Bounded, causal exploration of alternative speculative depths."""
from collections import deque
from dataclasses import dataclass, replace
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
    Optional acceptance pooling assumes a shared conditional match law across
    depths; it does not pool expert costs or zero-acceptance streaks.
    Optional expert-cost calibration uses recent completed full-block logical
    expert-byte observations per requested depth, including the K=0 baseline.
    It does not estimate physical DRAM traffic or effective bandwidth.
    Optional probe credit is earned only on completed non-probe blocks and
    charged the entire forecast probe cost in baseline-block units. This is
    an accounting bound on modeled gross spend, not a latency guarantee.
    """

    def __init__(self, *, prior_strength: int = 8, interval: int | None = 8,
                 max_probe_cost_ratio: float = 2.0, window: int | None = None,
                 max_zero_accepts: int | None = None,
                 expert_cost_window: int | None = None,
                 probe_budget_fraction: float | None = None,
                 pool_acceptance_depths: bool = False):
        if interval is not None and (type(interval) is not int or interval < 2):
            raise ValueError("Probe interval must be an integer >= 2 or None")
        if (isinstance(max_probe_cost_ratio, bool) or
                not isfinite(max_probe_cost_ratio) or max_probe_cost_ratio < 1):
            raise ValueError("Probe cost ratio must be finite and at least one")
        if max_zero_accepts is not None and (type(max_zero_accepts) is not int
                                             or max_zero_accepts < 1):
            raise ValueError("Maximum zero accepts must be a positive integer or None")
        if expert_cost_window is not None and (type(expert_cost_window) is not int
                                               or not 1 <= expert_cost_window <= 1_000_000):
            raise ValueError("Expert cost window must be an integer in [1, 1000000] or None")
        if probe_budget_fraction is not None and (
                isinstance(probe_budget_fraction, bool) or
                not isfinite(probe_budget_fraction) or
                not 0 <= probe_budget_fraction <= 1):
            raise ValueError("Probe budget fraction must be in [0, 1] or None")
        self._probe_budget_fraction = probe_budget_fraction
        self._probe_credit = 0.0
        self._pending_probe_charge = 0.0
        self._expert_cost_window = expert_cost_window
        self._expert_costs: dict[int, deque[int]] = {}
        self._max_zero_accepts = max_zero_accepts
        self._zero_streak: dict[int, int] = {}
        self._calibration = AcceptanceCalibration(
            prior_strength=prior_strength, window=window,
            pool_depths=pool_acceptance_depths)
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

    @property
    def probe_credit(self) -> float:
        """Available modeled credit, in units of baseline block cost."""
        return self._probe_credit

    def counts(self, depth: int) -> tuple[tuple[int, int], ...]:
        return self._calibration.counts(depth)

    def choose(self, priors: Sequence[Forecast], *, remaining_tokens: int,
               min_speedup: float = 1.05) -> Decision:
        """Select a normal or exploratory depth without using current outcomes."""
        if self._pending is not None:
            raise RuntimeError("Complete or abort the pending block before choosing")
        forecasts = [self._calibration.calibrate(f) for f in priors]
        if self._expert_cost_window is not None:
            # Validate original costs before replacing them with observations.
            for f in forecasts:
                evaluate(f)
            forecasts = [self._with_expert_cost(f) for f in forecasts]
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
        charge = 0.0
        if self._interval is not None and (self._completed + 1) % self._interval == 0:
            estimates = [evaluate(f) for f in forecasts]
            baseline = next(e for e in estimates if e.depth == 0)
            alternatives = sorted(
                (e for e in estimates
                 if 0 < e.depth < remaining_tokens and e.depth != preferred.depth
                 and e.seconds / baseline.seconds <= self._max_ratio
                 and (self._probe_budget_fraction is None or
                      0 < e.seconds / baseline.seconds <= self._probe_credit)),
                key=lambda e: e.depth,
            )
            if alternatives:
                probe = next((e for e in alternatives if e.depth > self._last_probe_depth),
                             alternatives[0])
                decision = Decision(probe, preferred.depth, True)
                charge = probe.seconds / baseline.seconds
        self._pending_probe_charge = charge
        self._pending = decision
        return decision

    def _with_expert_cost(self, forecast: Forecast) -> Forecast:
        history = self._expert_costs.get(forecast.depth)
        if not history:
            return forecast
        # Round up without converting byte counts to floating point.
        mean = (sum(history) + len(history) - 1) // len(history)
        calibrated = replace(forecast, expert_bytes=mean)
        # A zero observation cannot establish zero execution time. Retain the
        # prior when the model has no other positive cost component.
        if (mean == 0 and not forecast.fixed_seconds and not forecast.draft_bytes
                and not forecast.other_bytes):
            return forecast
        return calibrated

    def observe(self, *, proposed: int, accepted: int,
                observed_expert_bytes: int | None = None) -> None:
        """Complete the outstanding block, including short or empty proposals.

        Supply total logical expert-weight bytes across successful passes only
        for comparable complete blocks with correction/bonus work. Omit for
        terminal blocks or unknown costs. Short proposals never train costs.
        An explicit zero is a valid observation, distinct from missing data.
        """
        decision = self._pending
        if decision is None:
            raise RuntimeError("No pending block")
        if observed_expert_bytes is not None:
            if self._expert_cost_window is None:
                raise ValueError("Expert cost calibration is disabled")
            if (type(observed_expert_bytes) is not int
                    or not 0 <= observed_expert_bytes <= 2**63 - 1):
                raise ValueError("Observed expert bytes must fit a nonnegative signed 64-bit integer")
        # Validation happens before any cadence or cursor state changes.
        self._calibration.observe(decision.estimate.depth, proposed, accepted)
        if observed_expert_bytes is not None and proposed == decision.estimate.depth:
            history = self._expert_costs.setdefault(
                decision.estimate.depth, deque(maxlen=self._expert_cost_window))
            history.append(observed_expert_bytes)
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
        if self._probe_budget_fraction is not None:
            if decision.exploratory:
                self._probe_credit -= self._pending_probe_charge
            else:
                # Limit accumulated credit to the cost ceiling of one probe.
                self._probe_credit = min(self._max_ratio,
                                         self._probe_credit + self._probe_budget_fraction)
        self._pending_probe_charge = 0.0
        self._pending = None

    def abort(self) -> None:
        """Discard an unsuccessful execution without recording acceptance evidence."""
        if self._pending is None:
            raise RuntimeError("No pending block")
        self._pending_probe_charge = 0.0
        self._pending = None
