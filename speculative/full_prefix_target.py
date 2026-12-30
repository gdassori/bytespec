"""Stateless causal-logit reference target; no KV-cache acceleration."""
from __future__ import annotations

from typing import Callable, Sequence


class FullPrefixTarget:
    """Adapt full-prefix logits [1, sequence, vocabulary] to IncrementalTarget.

    The callback must be deterministic, stateless and causally masked, with
    row i predicting the token after input position i. This deliberately
    recomputes every prefix, including rollback; it is a correctness control,
    not a realistic KV-cache latency baseline. Only the last row is retained.
    """

    def __init__(self, infer: Callable, prompt: Sequence[int], *,
                 vocab_size: int, context_limit: int):
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("Invalid vocabulary size")
        if type(context_limit) is not int or context_limit < 1:
            raise ValueError("Invalid context limit")
        self._infer = infer
        self._vocab_size = vocab_size
        self._context_limit = context_limit
        prefix = tuple(prompt)
        self._state = (prefix, self._rows(prefix, len(prefix) - 1)[0])

    def _rows(self, prefix: tuple[int, ...], first: int):
        import numpy as np

        if not 1 <= len(prefix) <= self._context_limit:
            raise ValueError("Invalid prefix length")
        if any(type(t) is not int or not 0 <= t < self._vocab_size for t in prefix):
            raise ValueError("Token outside vocabulary")
        output = np.asarray(self._infer(np.asarray([prefix], dtype=np.int64)))
        if (output.shape != (1, len(prefix), self._vocab_size)
                or not np.issubdtype(output.dtype, np.floating)
                or output.dtype.itemsize > 8):
            raise ValueError("Expected floating causal logits [1, sequence, vocabulary]")
        rows = output[0, first:]
        # Copy into immutable Python values before a backend can reuse its buffer.
        if not np.isfinite(rows).all():
            raise ValueError("Non-finite target logits")
        return tuple(tuple(float(v) for v in row) for row in rows)

    @property
    def length(self) -> int:
        return len(self._state[0])

    def next_logits(self) -> tuple[float, ...]:
        return self._state[1]

    def append(self, tokens: tuple[int, ...]) -> tuple[tuple[float, ...], ...]:
        tokens = tuple(tokens)
        if not tokens:
            raise ValueError("Expected a nonempty append")
        prefix = self._state[0] + tokens
        rows = self._rows(prefix, self.length)
        self._state = (prefix, rows[-1])
        return rows

    def truncate(self, length: int) -> None:
        if type(length) is not int or not 1 <= length <= self.length:
            raise ValueError("Invalid retained length")
        if length == self.length:
            return
        prefix = self._state[0][:length]
        self._state = (prefix, self._rows(prefix, length - 1)[0])


def from_openvino_compiled(compiled, prompt: Sequence[int], *,
                           vocab_size: int, context_limit: int) -> FullPrefixTarget:
    """Use a dedicated request from a trusted, stateless OpenVINO export.

    Only the narrow one-input (int64 input_ids), one-output (logits) contract
    is supported. No implicit masking, stateful GenAI/KV, extra inputs, or
    automatic device selection. The caller owns compilation, device choice,
    artifact identity, tokenizer identity and causal-model validation.
    """
    if len(compiled.inputs) != 1 or len(compiled.outputs) != 1:
        raise ValueError("Expected one input_ids port and one logits port")
    input_port, output_port = compiled.inputs[0], compiled.outputs[0]
    if ("input_ids" not in input_port.get_names()
            or input_port.get_element_type().get_type_name() != "i64"
            or "logits" not in output_port.get_names()
            or output_port.get_element_type().get_type_name() not in ("f16", "f32", "f64")):
        raise ValueError("Expected int64 input_ids and f16/f32/f64 logits")
    request = compiled.create_infer_request()
    if request.query_state():
        raise ValueError("Stateful exports are not supported by the full-prefix control")

    def infer(ids):
        request.infer({0: ids})
        return request.get_output_tensor(0).data

    return FullPrefixTarget(infer, prompt, vocab_size=vocab_size,
                            context_limit=context_limit)
