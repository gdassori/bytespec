"""Matched real-export greedy parity control (not a KV-cache benchmark)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from time import perf_counter
from typing import Callable, Sequence

from speculative.cached_generate import generate_cached
from speculative.export_identity import fingerprint_export
from speculative.full_prefix_target import from_openvino_compiled
from speculative.ov_drafter import load_drafter, require_same_tokenizer


def _validate(prompt, vocab_size, context_limit, eos, max_new_tokens):
    for value, minimum in ((vocab_size, 1), (context_limit, 3), (max_new_tokens, 2)):
        if type(value) is not int or value < minimum:
            raise ValueError("Invalid token settings")
    if (not prompt or len(prompt) + 2 > context_limit or prompt[-1] == eos
            or any(type(t) is not int or not 0 <= t < vocab_size for t in (*prompt, eos))):
        raise ValueError("Invalid pretokenized prompt or EOS")


def compare(factory: Callable, drafter, prompt: Sequence[int], *,
            vocab_size: int, context_limit: int, eos: int, max_new_tokens: int) -> dict:
    """Fresh target requests per policy, identical committed input semantics."""
    prompt = tuple(prompt)
    _validate(prompt, vocab_size, context_limit, eos, max_new_tokens)
    settings = dict(vocab_size=vocab_size, context_limit=context_limit,
                    eos=eos, max_new_tokens=max_new_tokens)
    results = {}
    finals = {}
    for depth in (0, 1):
        target = factory(prompt)
        started = perf_counter()
        generated = generate_cached(target, prompt, depth=depth,
                                    drafter=drafter if depth else None, **settings)
        elapsed = perf_counter() - started
        finals[depth] = tuple(target.next_logits())
        if len(finals[depth]) != vocab_size or not all(map(math.isfinite, finals[depth])):
            raise ValueError("Invalid final target logits")
        results[depth] = {
            "tokens": list(generated.emitted), "terminated": generated.terminated,
            "blocks": len(generated.blocks),
            "proposed": sum(len(b.proposed) for b in generated.blocks),
            "accepted": sum(b.verification.accepted_draft_tokens for b in generated.blocks),
            "generation_wall_seconds": elapsed,
        }
    parity = (results[0]["tokens"], results[0]["terminated"]) == (
        results[1]["tokens"], results[1]["terminated"])
    final_logits_match = all(math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-5)
                             for a, b in zip(finals[0], finals[1]))
    if not parity or not final_logits_match:
        raise ValueError("Matched greedy output or final target logits diverged")
    return {"scope": "full_prefix_real_export_correctness_control",
            "token_parity": parity, "final_logits_match": final_logits_match,
            "logit_tolerance": {"relative": 1e-4, "absolute": 1e-5},
            "policies": {str(k): v for k, v in results.items()},
            "proposal_exercised": results[1]["proposed"] > 0,
            "execution_verified": False}


def _check_export(path: Path, expected: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Expected pinned lowercase export SHA-256")
    actual = fingerprint_export(path)
    if actual["sha256"] != expected:
        raise ValueError("Export fingerprint mismatch")
    return actual


def run_exports(*, target: Path, draft: Path, target_sha256: str, draft_sha256: str,
                target_device: str, draft_device: str, prompt: Sequence[int],
                vocab_size: int, context_limit: int, eos: int, max_new_tokens: int) -> dict:
    """Load only trusted local, immutable exports; never fetch/install models."""
    prompt = tuple(prompt)
    _validate(prompt, vocab_size, context_limit, eos, max_new_tokens)
    if target_device not in ("CPU", "GPU") or draft_device not in ("CPU", "NPU"):
        raise ValueError("Expected explicit CPU/GPU target and CPU/NPU draft")
    target, draft = Path(target), Path(draft)
    before_target = _check_export(target, target_sha256)
    before_draft = _check_export(draft, draft_sha256)
    tokenizer = require_same_tokenizer(draft / "tokenizer.json", target / "tokenizer.json")
    ir = target / "openvino_model.xml"
    if not ir.is_file() or not ir.with_suffix(".bin").is_file():
        raise ValueError("Missing target IR pair")

    import openvino as ov
    import openvino_genai as genai

    core = ov.Core()
    available = set(core.available_devices)
    for device in (target_device, draft_device):
        if not any(d == device or d.startswith(device + ".") for d in available):
            raise RuntimeError(f"Requested device unavailable: {device}")
    compiled = core.compile_model(str(ir), target_device)
    settings = dict(vocab_size=vocab_size, context_limit=context_limit)
    drafter = load_drafter(draft, target / "tokenizer.json", device=draft_device,
                           eos=eos, **settings)
    report = compare(lambda prefix: from_openvino_compiled(compiled, prefix, **settings),
                     drafter, prompt, eos=eos, max_new_tokens=max_new_tokens, **settings)
    if (_check_export(target, target_sha256) != before_target
            or _check_export(draft, draft_sha256) != before_draft):
        raise RuntimeError("Export changed during comparison")
    if require_same_tokenizer(draft / "tokenizer.json", target / "tokenizer.json") != tokenizer:
        raise RuntimeError("Tokenizer changed during comparison")
    report.update(target_export_sha256=target_sha256, draft_export_sha256=draft_sha256,
                  tokenizer_sha256=tokenizer, target_device_requested=target_device,
                  draft_device_requested=draft_device, openvino_version=ov.__version__,
                  genai_version=getattr(genai, "__version__", "unknown"), prompt=list(prompt),
                  eos=eos, max_new_tokens=max_new_tokens, **settings)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "draft"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--target-device", choices=("CPU", "GPU"), required=True)
    parser.add_argument("--draft-device", choices=("CPU", "NPU"), required=True)
    parser.add_argument("--prompt", type=Path, required=True, help="JSON array of token IDs")
    for name in ("eos", "vocab-size", "context-limit", "max-new-tokens"):
        parser.add_argument("--" + name, type=int, required=True)
    args = vars(parser.parse_args())
    args["prompt"] = json.loads(args["prompt"].read_text(encoding="utf-8"))
    if type(args["prompt"]) is not list:
        parser.error("Expected a JSON token array")
    print(json.dumps(run_exports(**args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
