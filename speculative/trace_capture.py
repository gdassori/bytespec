"""Capture sequential greedy traces without speculative or target-cache state."""
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from typing import Callable, Sequence

from speculative.trace_manifest import load_manifest


@dataclass(frozen=True)
class TraceRequest:
    id: str
    workload: str
    prompt: tuple[int, ...]
    max_new_tokens: int


def capture_manifest(requests: Sequence[TraceRequest],
                     next_token: Callable[[tuple[int, ...]], int], *,
                     provenance: str, target_revision: str, tokenizer_sha256: str,
                     runtime: str, vocab_size: int, context_limit: int, eos: int) -> bytes:
    """Record one target decision per emitted token, with immutable prefixes.

    The callback must be stateless and implement the declared greedy settings.
    Validate every request before invoking it; return no partial manifest on
    failure. Provenance and artifact labels are supplied by the caller.
    """
    def encode(obj):
        return (json.dumps(obj, sort_keys=True, separators=(",", ":"),
                           allow_nan=False) + "\n").encode("utf-8")

    cases = []
    for request in requests:
        prompt = list(request.prompt)
        limit = request.max_new_tokens
        # A placeholder EOS makes a valid early-stop trace for preflight only.
        needs_token = (type(limit) is int and limit > 0 and
                       type(context_limit) is int and len(prompt) < context_limit)
        cases.append(dict(id=request.id, workload=request.workload, prompt=prompt,
                          max_new_tokens=limit, continuation=[eos] if needs_token else []))
    obj = dict(version=1, provenance=provenance, target_revision=target_revision,
               tokenizer_sha256=tokenizer_sha256, runtime=runtime, vocab_size=vocab_size,
               context_limit=context_limit, eos=eos, cases=cases)
    validated = load_manifest(encode(obj))
    for case, item in zip(validated.cases, cases):
        generated: list[int] = []
        budget = min(case.max_new_tokens, context_limit - len(case.prompt))
        for _ in range(budget):
            token = next_token(case.prompt + tuple(generated))
            if type(token) is not int or not 0 <= token < vocab_size:
                raise ValueError(f"Invalid target token for case {case.id}")
            generated.append(token)
            if token == eos:
                break
        item["continuation"] = generated
    raw = encode(obj)
    load_manifest(raw)
    return raw


def capture_torchscript(requests: Sequence[TraceRequest], *, model_bytes: bytes,
                        tokenizer_bytes: bytes, provenance: str, vocab_size: int,
                        context_limit: int, eos: int) -> bytes:
    """Run a trusted, stateless TorchScript CPU model with full-prefix input.

    Its forward method accepts int64 [1, sequence] and returns floating
    next-token logits [1, vocab_size]. No sampling, cache, or padding is used.
    Hash the exact loaded model and supplied tokenizer bytes. The caller must
    ensure the tokenizer and pretokenized requests actually match the model.
    """
    import torch

    if not isinstance(model_bytes, bytes) or not model_bytes:
        raise ValueError("Expected nonempty model bytes")
    if not isinstance(tokenizer_bytes, bytes) or not tokenizer_bytes:
        raise ValueError("Expected nonempty tokenizer bytes")
    model = torch.jit.load(io.BytesIO(model_bytes), map_location="cpu").eval()

    def next_token(prefix):
        with torch.inference_mode():
            logits = model(torch.tensor([prefix], dtype=torch.int64, device="cpu"))
            if (not isinstance(logits, torch.Tensor) or logits.device.type != "cpu" or
                    tuple(logits.shape) != (1, vocab_size) or not logits.is_floating_point() or
                    not bool(torch.isfinite(logits).all())):
                raise ValueError("Expected finite floating CPU logits of shape [1, vocab_size]")
            # argmax returns the first index in a tie.
            return int(logits.argmax(dim=-1).item())

    return capture_manifest(
        requests, next_token, provenance=provenance,
        target_revision="torchscript-sha256:" + sha256(model_bytes).hexdigest(),
        tokenizer_sha256=sha256(tokenizer_bytes).hexdigest(),
        runtime=f"torch {torch.__version__}; CPU; full-prefix greedy; first-index ties; "
                f"threads={torch.get_num_threads()}; interop={torch.get_num_interop_threads()}",
        vocab_size=vocab_size, context_limit=context_limit, eos=eos)
