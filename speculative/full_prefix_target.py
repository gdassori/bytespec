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

    Support unpadded int64 input_ids, optional attention_mask and
    position_ids, and one logits output. Reject external or hidden KV state,
    unknown inputs and automatic device selection. The caller owns
    compilation, device choice, artifact/tokenizer identity and causal-model
    validation.
    """
    import numpy as np

    if len(compiled.outputs) != 1:
        raise ValueError("Expected one logits port")
    allowed = {"input_ids", "attention_mask", "position_ids"}
    ports = {}
    for index, port in enumerate(compiled.inputs):
        names = allowed.intersection(port.get_names())
        if len(names) != 1 or port.get_element_type().get_type_name() != "i64":
            raise ValueError("Expected int64 input_ids and optional attention_mask/position_ids")
        name = names.pop()
        if name in ports:
            raise ValueError("Duplicate recognized input port")
        ports[name] = index
    if "input_ids" not in ports:
        raise ValueError("Expected int64 input_ids")
    output_port = compiled.outputs[0]
    if ("logits" not in output_port.get_names()
            or output_port.get_element_type().get_type_name() not in ("f16", "f32", "f64")):
        raise ValueError("Expected f16/f32/f64 logits")
    request = compiled.create_infer_request()
    if request.query_state():
        raise ValueError("Stateful exports are not supported by the full-prefix control")

    def infer(ids):
        inputs = {ports["input_ids"]: ids}
        if "attention_mask" in ports:
            inputs[ports["attention_mask"]] = np.ones_like(ids)
        if "position_ids" in ports:
            inputs[ports["position_ids"]] = np.arange(ids.shape[1], dtype=np.int64)[None, :]
        request.infer(inputs)
        return request.get_output_tensor(0).data

    return FullPrefixTarget(infer, prompt, vocab_size=vocab_size,
                            context_limit=context_limit)
