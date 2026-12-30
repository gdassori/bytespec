"""Synthetic CPU MoE attention and per-pass logical expert-weight accounting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from speculative.attention_cache_cpu import AttentionCache, TinyAttention
from speculative.cached import verify_cached_block
from speculative.pass_traffic import VerificationTraffic, account_verification_passes
from speculative.reference import VerificationResult
from speculative.route_capture import capture_selected_routes
from speculative.traffic import LayerTraffic, account_routes


class TinyMoEAttention(TinyAttention):
    """Single routed layer with actual grouped CPU dispatch, not a trained LLM."""

    def __init__(self, vocab_size: int, context_limit: int, width: int = 12,
                 seed: int = 162, experts: int = 6, top_k: int = 2):
        import torch

        if (type(experts) is not int or type(top_k) is not int
                or not 1 <= top_k <= experts):
            raise ValueError("Invalid expert configuration")
        super().__init__(vocab_size, context_limit, width, seed)
        self.top_k = top_k
        generator = torch.Generator(device="cpu").manual_seed(seed + 1)

        def weights(*shape):
            return torch.randn(*shape, generator=generator, dtype=torch.float64,
                               device="cpu") / width ** 0.5

        self._router = weights(width, experts)
        self._up = weights(experts, width, 2 * width)
        self._down = weights(experts, 2 * width, width)

    def expert_sizes(self) -> dict[int, int]:
        """Logical stored expert weights only; excludes router and activations."""
        return {
            expert: (self._up[expert].numel() * self._up.element_size()
                     + self._down[expert].numel() * self._down.element_size())
            for expert in range(self._up.shape[0])
        }

    def _routed_readout(self, hidden):
        import torch

        scores = hidden @ self._router
        # Stable ordering gives lower expert IDs priority on exact ties.
        ids = scores.argsort(dim=-1, descending=True, stable=True)[:, :self.top_k]
        gates = scores.gather(1, ids).softmax(-1)
        # Each expert receives only its selected positions. Preserve rank order
        # in the final reduction so grouped dispatch is not a different router.
        contributions = hidden.new_empty((len(hidden), self.top_k, self.width))
        for expert in range(self._up.shape[0]):
            positions, ranks = torch.where(ids == expert)
            if positions.numel():
                values = (hidden[positions] @ self._up[expert]).relu()
                contributions[positions, ranks] = values @ self._down[expert]
        mixed = (contributions * gates.unsqueeze(-1)).sum(dim=1)
        return (hidden + mixed) @ self._out, ids

    def _readout(self, hidden):
        return self._routed_readout(hidden)[0]


@dataclass(frozen=True)
class ExpertPass:
    """One completed append; rollback does not erase its evaluated routes."""
    routes: tuple[tuple[int, ...], ...]
    traffic: LayerTraffic


@dataclass(frozen=True)
class RoutedVerification:
    result: VerificationResult
    passes: tuple[ExpertPass, ...]
    expert_sizes: tuple[tuple[int, int], ...]

    @property
    def union_expert_bytes(self) -> int:
        """Cold-pass estimate: no assumed reuse across separate appends."""
        return sum(p.traffic.union_bytes for p in self.passes)

    @property
    def unshared_expert_bytes(self) -> int:
        return sum(p.traffic.unshared_bytes for p in self.passes)

    @property
    def expert_bytes_per_emitted_token(self) -> float | None:
        emitted = len(self.result.emitted)
        return self.union_expert_bytes / emitted if emitted else None

    def modeled_traffic(self, *,
                        nonexpert_bytes: int = 0,
                        drafter_bytes: int = 0) -> VerificationTraffic:
        """Replay the captured passes with explicit block-wide logical costs.

        Use the immutable size snapshot from capture. An empty verification
        cannot be normalized per emitted token and is rejected. The pooled
        scenario is hypothetical cross-pass reuse, not measured DRAM traffic.
        """
        report = account_verification_passes(
            [{0: p.routes} for p in self.passes], {0: dict(self.expert_sizes)},
            emitted_tokens=len(self.result.emitted),
            accepted_draft_tokens=self.result.accepted_draft_tokens,
            nonexpert_bytes=nonexpert_bytes, drafter_bytes=drafter_bytes)
        if report.passes != tuple((p.traffic,) for p in self.passes):
            raise ValueError("Expert sizes disagree with captured pass accounting")
        return report


class MoEAttentionCache(AttentionCache):
    """Instrument successful verification calls; exclude prompt prefill.

    Single-stream CPU correctness control. Host route capture perturbs timing.
    Failed verifications do not return accounting, even if work was attempted.
    These are logical expert-weight estimates, not measured DRAM traffic.
    """

    def __init__(self, model: TinyMoEAttention, prefix: Sequence[int]):
        self._trace: list[ExpertPass] | None = None
        super().__init__(model, prefix)

    def _readout(self, hidden):
        rows, ids = self._model._routed_readout(hidden)
        if self._trace is not None:
            routes = capture_selected_routes({0: ids})
            traffic = account_routes(routes, {0: self._model.expert_sizes()})
            self._trace.append(ExpertPass(routes[0], traffic[0]))
        return rows

    def verify_with_traffic(self, proposed: Sequence[int], *,
                            remaining: int, eos: int) -> RoutedVerification:
        if self._trace is not None:
            raise RuntimeError("Nested route capture is not supported")
        sizes = tuple(sorted(self._model.expert_sizes().items()))
        trace: list[ExpertPass] = []
        self._trace = trace
        try:
            result = verify_cached_block(
                self, proposed, vocab_size=self._model.vocab_size,
                context_limit=self._model.context_limit,
                remaining=remaining, eos=eos)
            return RoutedVerification(result, tuple(trace), sizes)
        finally:
            self._trace = None
