"""Bind the OpenVINO greedy adapter to a matched offline replay report."""
from pathlib import Path
from typing import Callable, Sequence

from speculative.depth import Forecast
from speculative.ov_drafter import GreedyDrafter, load_drafter, require_same_tokenizer
from speculative.replay_report import compare_drafter
from speculative.trace_manifest import load_manifest


class _DeferredDrafter:
    """Own one pipeline per replay, creating it only for a positive draft request."""

    def __init__(self, load: Callable[[], GreedyDrafter]):
        self._load = load
        self._drafter: GreedyDrafter | None = None

    def propose(self, prefix: Sequence[int], depth: int, remaining: int) -> tuple[int, ...]:
        # Replay calls the drafter only for a positive, budget-clipped depth.
        if self._drafter is None:
            self._drafter = self._load()
        return self._drafter.propose(prefix, depth, remaining)


def compare_openvino(raw: bytes, forecasts: Sequence[Forecast], *,
                     fixed_depths: Sequence[int], model: Path, target_tokenizer: Path,
                     device: str, drafter_revision: str, drafter_runtime: str,
                     prior_strength: int = 8, interval: int | None = 8,
                     max_probe_cost_ratio: float = 2.0, window: int | None = None,
                     max_zero_accepts: int | None = None,
                     min_speedup: float = 1.05) -> dict:
    """Use manifest token settings and verify local tokenizer bytes before loading.

    Keep exports immutable throughout the run. The caller must establish model
    identity, actual tokenizer binding, compatible context limits and runtime
    configuration. Device is a request, never proof of accelerator execution.
    The target is an offline trace and costs are modeled, not measured.
    """
    manifest = load_manifest(raw)
    if device not in ("CPU", "NPU"):
        raise ValueError("Use explicit CPU or NPU")
    fingerprint = require_same_tokenizer(model / "tokenizer.json", target_tokenizer)
    if fingerprint != manifest.tokenizer_sha256:
        raise ValueError("Local tokenizer does not match the trace manifest")

    def load() -> GreedyDrafter:
        if require_same_tokenizer(model / "tokenizer.json", target_tokenizer) != fingerprint:
            raise ValueError("Tokenizer changed during replay")
        return load_drafter(model, target_tokenizer, device=device,
                            vocab_size=manifest.vocab_size,
                            context_limit=manifest.context_limit, eos=manifest.eos)

    def factory() -> _DeferredDrafter:
        return _DeferredDrafter(load)

    report = compare_drafter(
        raw, forecasts, fixed_depths=fixed_depths, drafter_factory=factory,
        drafter_revision=drafter_revision, drafter_runtime=drafter_runtime,
        drafter_tokenizer_sha256=fingerprint, prior_strength=prior_strength,
        interval=interval, max_probe_cost_ratio=max_probe_cost_ratio, window=window,
        max_zero_accepts=max_zero_accepts, min_speedup=min_speedup,
    )
    report["drafter"]["requested_device"] = device
    return report
