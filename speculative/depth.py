"""Pre-draft depth selection using estimated serialized stage costs."""
from dataclasses import dataclass
from math import isfinite
from typing import Sequence


def _nonnegative(value: float, name: str) -> None:
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class Forecast:
    # Conditional probabilities given survival of all earlier draft positions.
    acceptance: tuple[float, ...]
    draft_bytes: int
    expert_bytes: int
    other_bytes: int
    fixed_seconds: float
    draft_bytes_per_second: float
    expert_bytes_per_second: float
    other_bytes_per_second: float

    @property
    def depth(self) -> int:
        return len(self.acceptance)


@dataclass(frozen=True)
class Estimate:
    depth: int
    emitted: float
    seconds: float
    bytes: int

    @property
    def seconds_per_token(self) -> float:
        return self.seconds / self.emitted

    @property
    def bytes_per_token(self) -> float:
        return self.bytes / self.emitted


def evaluate(f: Forecast) -> Estimate:
    """Estimate one complete block, including rejected work and correction."""
    _nonnegative(f.fixed_seconds, "fixed_seconds")
    seconds = f.fixed_seconds
    total_bytes = 0
    for count, rate in ((f.draft_bytes, f.draft_bytes_per_second),
                        (f.expert_bytes, f.expert_bytes_per_second),
                        (f.other_bytes, f.other_bytes_per_second)):
        if type(count) is not int or count < 0:
            raise ValueError("Byte counts must be nonnegative integers")
        if not isfinite(rate) or rate <= 0:
            raise ValueError("Effective bandwidth must be finite and positive")
        total_bytes += count
        seconds += count / rate
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("Block time must be finite and positive")
    if f.depth == 0 and f.draft_bytes:
        raise ValueError("Autoregressive baseline cannot have draft bytes")
    survival = emitted = 1.0
    for probability in f.acceptance:
        _nonnegative(probability, "acceptance")
        if probability > 1:
            raise ValueError("Acceptance cannot exceed one")
        survival *= probability
        emitted += survival
    return Estimate(f.depth, emitted, seconds, total_bytes)


def choose_depth(forecasts: Sequence[Forecast], *, remaining_tokens: int,
                 min_speedup: float = 1.05) -> Estimate:
    """Choose before sampling the current draft; never modify its token law.

    K=0 is mandatory. A candidate must fit K+1 tokens in the remaining budget
    and beat the baseline by the requested modeled speedup. EOS effects and
    overlap are deliberately excluded from this first model.
    """
    if type(remaining_tokens) is not int or remaining_tokens < 1:
        raise ValueError("Remaining token budget must be a positive integer")
    if not isfinite(min_speedup) or min_speedup < 1:
        raise ValueError("Minimum speedup must be finite and at least one")
    estimates = [evaluate(f) for f in forecasts]
    by_depth = {e.depth: e for e in estimates}
    if len(by_depth) != len(estimates) or 0 not in by_depth:
        raise ValueError("Unique depths and an autoregressive baseline are required")
    baseline = by_depth[0]
    eligible = [e for e in estimates if e.depth < remaining_tokens]
    best = min(eligible, key=lambda e: (e.seconds_per_token, e.depth))
    if best.seconds_per_token >= baseline.seconds_per_token:
        return baseline
    if best.seconds_per_token > baseline.seconds_per_token / min_speedup:
        return baseline
    return best
