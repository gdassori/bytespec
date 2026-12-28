"""Stateless full-prefix CPU control for batched greedy verification."""
from typing import Sequence

from speculative.reference import VerificationResult


def verify_torch_block(model, prefix: Sequence[int], proposed: Sequence[int], *,
                       vocab_size: int, context_limit: int, remaining: int,
                       eos: int) -> VerificationResult:
    """Verify one block with a causal model returning [1, sequence, vocabulary] logits.

    The caller owns the committed prefix and must append only emitted tokens.
    The model must be deterministic, stateless, in evaluation mode, and causal.
    Reserve one slot for a correction or bonus; trim proposals to fit. This
    control deliberately recomputes the full prefix and has no physical KV cache.
    Terminated denotes EOS only, not exhaustion of the external token budget.
    """
    import torch

    for name, value, minimum in (("vocab_size", vocab_size, 1),
                                 ("context_limit", context_limit, 1),
                                 ("remaining", remaining, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {name}")
    prefix, proposed = tuple(prefix), tuple(proposed)
    if not prefix or len(prefix) > context_limit:
        raise ValueError("Invalid prefix length")
    if any(type(t) is not int or not 0 <= t < vocab_size
           for t in (*prefix, *proposed, eos)):
        raise ValueError("Token outside vocabulary")
    if eos in proposed[:-1]:
        raise ValueError("Draft must end at EOS")
    budget = min(remaining, context_limit - len(prefix))
    if budget == 0:
        return VerificationResult((), 0, None, False)
    proposed = proposed[:budget - 1]
    tokens = prefix + proposed
    with torch.inference_mode():
        logits = model(torch.tensor([tokens], dtype=torch.int64, device="cpu"))
        if (not isinstance(logits, torch.Tensor) or logits.device.type != "cpu" or
                tuple(logits.shape) != (1, len(tokens), vocab_size) or
                not logits.is_floating_point()):
            raise ValueError("Expected floating CPU logits of shape [1, sequence, vocabulary]")
        rows = logits[0, len(prefix) - 1:]
        if not bool(torch.isfinite(rows).all()):
            raise ValueError("Nonfinite verification logits")
        expected = rows.argmax(dim=-1).tolist()
    for i, token in enumerate(proposed):
        if token != expected[i]:
            correction = expected[i]
            return VerificationResult(proposed[:i] + (correction,), i, i, correction == eos)
        if token == eos:
            return VerificationResult(proposed[:i + 1], i + 1, None, True)
    bonus = expected[-1]
    return VerificationResult(proposed + (bonus,), len(proposed), None, bonus == eos)
