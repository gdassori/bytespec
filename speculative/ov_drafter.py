"""Stateless greedy token-ID drafter for OpenVINO GenAI."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Callable, Sequence


def require_same_tokenizer(draft: Path, target: Path) -> str:
    """Conservative identity gate; both files must describe the actual exports."""
    left, right = (sha256(path.read_bytes()).hexdigest() for path in (draft, target))
    if left != right:
        raise ValueError("Tokenizer fingerprints differ")
    return left


class GreedyDrafter:
    def __init__(self, generate: Callable, tensor: Callable, *, vocab_size: int,
                 context_limit: int, eos: int):
        if type(vocab_size) is not int or vocab_size <= 0:
            raise ValueError("Invalid vocabulary size")
        if type(context_limit) is not int or context_limit < 2:
            raise ValueError("Invalid context limit")
        self.vocab_size = vocab_size
        self.context_limit = context_limit
        self._validate_tokens((eos,))
        self.eos = eos
        self._generate = generate
        self._tensor = tensor

    def _validate_tokens(self, tokens: Sequence[int]) -> None:
        if any(type(t) is not int or not 0 <= t < self.vocab_size for t in tokens):
            raise ValueError("Invalid token ID")

    def propose(self, prefix: Sequence[int], depth: int, remaining: int) -> tuple[int, ...]:
        """Reserve one position for a target correction/bonus; never retain draft state."""
        prefix = tuple(prefix)
        self._validate_tokens(prefix)
        if not prefix or len(prefix) > self.context_limit:
            raise ValueError("Invalid prefix length")
        if type(depth) is not int or type(remaining) is not int or min(depth, remaining) < 0:
            raise ValueError("Invalid generation budget")
        k = min(depth, max(0, remaining - 1), max(0, self.context_limit - len(prefix) - 1))
        if k == 0:
            return ()
        # Tensor input prevents detokenization or implicit chat-template formatting.
        result = self._generate(self._tensor([list(prefix)]), max_new_tokens=k,
                                do_sample=False, num_beams=1, num_return_sequences=1,
                                echo=False, eos_token_id=self.eos)
        sequences = result.tokens
        if len(sequences) != 1:
            raise RuntimeError("Expected one encoded sequence")
        tokens = tuple(sequences[0])
        self._validate_tokens(tokens)
        if len(tokens) > k:
            raise RuntimeError("Backend exceeded draft budget")
        if self.eos in tokens:
            return tokens[:tokens.index(self.eos) + 1]
        if len(tokens) != k:
            raise RuntimeError("Unexpected early stop without EOS")
        return tokens


def load_drafter(model: Path, target_tokenizer: Path, *, device: str,
                 vocab_size: int, context_limit: int, eos: int) -> GreedyDrafter:
    """Load a dedicated non-chat pipeline; device request is not hardware evidence."""
    if device not in ("CPU", "NPU"):
        raise ValueError("Use explicit CPU or NPU")
    require_same_tokenizer(model / "tokenizer.json", target_tokenizer)
    import numpy as np
    import openvino as ov
    import openvino_genai as genai

    pipeline = genai.LLMPipeline(str(model), device)
    return GreedyDrafter(pipeline.generate, lambda ids: ov.Tensor(np.asarray(ids, dtype=np.int64)),
                         vocab_size=vocab_size, context_limit=context_limit, eos=eos)
