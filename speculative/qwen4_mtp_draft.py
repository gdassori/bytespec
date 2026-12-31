"""Independent one-token Qwen4 MTP inference for a bounded text prefix.

The host gathers checkpoint rows, selects expert IDs and the greedy token,
and owns the rollback cursor. All learned projections, attention, HC and
SwiGLU run on one explicitly verified OpenVINO device. CPU is an explicit
test control only. No automatic device selection or fallback is permitted.
"""
from time import perf_counter_ns

from benchmarks.npu_probe import verified_execution
from speculative.qwen4_mtp_weights import CACHE_LIMIT, load_draft
from speculative.qwen4_q8_0 import build_q8_0_matmul, decode_q8_0
from speculative.qwen4_text_rope import text_phase


class _Endpoint:
    def __init__(self, core, graph, device):
        config = {"INFERENCE_PRECISION_HINT": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0}
        start = perf_counter_ns()
        compiled = core.compile_model(graph, device, config if device == "CPU" else {})
        devices = compiled.get_property("EXECUTION_DEVICES")
        if not verified_execution(device, devices):
            raise RuntimeError("MTP graph did not compile exclusively on " + device)
        self.devices = [devices] if isinstance(devices, str) else list(devices)
        self.shapes = [tuple(port.shape) for port in graph.outputs]
        self.request = compiled.create_infer_request()
        self.compile_ns = perf_counter_ns() - start

    def __call__(self, inputs):
        import numpy as np
        result = self.request.infer(inputs, share_inputs=True)
        if len(result) != len(self.shapes):
            raise ValueError("Incomplete MTP inference")
        outputs = [result[i] for i in range(len(self.shapes))]
        for output, shape in zip(outputs, self.shapes):
            if (output.dtype != np.float32 or output.shape != shape
                    or not np.isfinite(output).all()):
                raise ValueError("Invalid MTP inference output")
        return outputs


def _expert_planes(weights):
    """Split immutable Q8_0 blocks once. Keep int8 codes and FP16 scales."""
    for tensor in (weights.gate, weights.up, weights.down):
        count, rows, stride = tensor.shape
        codes, scales = decode_q8_0(tensor.reshape(count * rows, stride))
        yield codes.reshape(count, rows, -1, 32)
        yield scales.reshape(count, rows, -1, 1)


class MtpDraft:
    """Single-sequence MTP session. Position zero consumes the first token/HC pair."""

    def __init__(self, path, device="NPU", *, high_tier_only=False):
        self._initialize(load_draft(path), device, high_tier_only=high_tier_only)

    def _initialize(self, weights, device, *, high_tier_only=False):
        import numpy as np
        import openvino as ov
        from speculative.qwen4_mtp_graph import build_attention, build_experts

        if device not in ("CPU", "NPU"):
            raise ValueError("Explicit CPU or NPU required")
        core = ov.Core()
        self.weights = weights
        self.device = device
        self.device_name = str(core.get_property(device, "FULL_DEVICE_NAME"))
        self.version = ov.__version__
        self.attention = _Endpoint(core, build_attention(weights), device)
        self.experts = _Endpoint(core, build_experts(weights), device)
        # ~816 MiB on the pinned core, prepared outside the timed decode loop.
        # Only the routed rows are gathered and sent to the device per proposal.
        self.planes = tuple(_expert_planes(weights.routed))
        self.vocabulary = "high-tier-only" if high_tier_only else "full"
        # Preserve logical ID order for ties. Physical rows are permuted, so a
        # high-tier shortlist is not the first N token IDs. Only drafts use it.
        rows = len(weights.hi) if high_tier_only else len(weights.inverse)
        self.tokens = np.flatnonzero(weights.inverse < rows)
        self.row_ids = weights.inverse[self.tokens]
        self.head = [_Endpoint(core, build_q8_0_matmul(rows), device)
                     for rows in weights.vocabulary(high_tier_only=high_tier_only)]
        _, groups, dim = weights.qkv.geometry(len(weights.front.enorm))
        self.keys = np.zeros((groups, CACHE_LIMIT - 1, dim), np.float32)
        self.values = np.zeros_like(self.keys)
        self.length = 0
        self.samples = []

    def details(self):
        """Return raw wall times, including host staging and device synchronization."""
        graphs = [self.attention, self.experts, *self.head]
        return {"requested_device": self.device, "device_name": self.device_name,
                "openvino_version": self.version, "cache_limit": CACHE_LIMIT,
                "vocabulary": self.vocabulary, "vocab_rows": len(self.tokens),
                "expert_plane_bytes": sum(p.nbytes for p in self.planes),
                "execution_devices": sorted({d for g in graphs for d in g.devices}),
                "attention_compile_ns": self.attention.compile_ns,
                "experts_compile_ns": self.experts.compile_ns,
                "vocab_compile_ns": [g.compile_ns for g in self.head],
                "samples": list(self.samples)}

    def rollback(self, length):
        """Keep exactly the first length committed token/HC pairs."""
        if type(length) is not int or not 0 <= length <= self.length:
            raise ValueError("Invalid MTP rollback")
        self.keys[:, length:self.length] = 0
        self.values[:, length:self.length] = 0
        self.length = length

    def prime(self, token, hidden, position):
        """Append known prefix state without evaluating experts or vocabulary logits."""
        self._advance(token, hidden, position, False)

    def step(self, token, hidden, position):
        """Return the greedy draft token and four-lane pre-head residual."""
        return self._advance(token, hidden, position, True)

    def _advance(self, token, hidden, position, predict):
        import numpy as np
        start = perf_counter_ns()
        w = self.weights
        if type(position) is not int or position != self.length or position >= CACHE_LIMIT:
            raise ValueError("Noncontiguous or oversized MTP prefix")
        if type(token) is not int or not 0 <= token < len(w.embedding):
            raise ValueError("Invalid MTP token ID")
        hidden = np.asarray(hidden)
        if (hidden.shape != w.front.hnorm.shape or hidden.dtype != np.float32
                or not np.isfinite(hidden).all()):
            raise ValueError("Expected finite lane-major FP32 target residual")
        phase = text_phase(position, context=CACHE_LIMIT, base=w.base, sections=w.sections)
        mask = np.zeros((1, 1, CACHE_LIMIT), np.float32)
        mask[..., position:-1] = -65504
        key, value, residual, x, inject, router, shared = self.attention(
            [w.token_row(token), hidden, phase, self.keys, self.values, mask])
        after_attn = perf_counter_ns()
        sample = {"position": position, "token": token, "attention_ns": after_attn - start}
        result = None
        if predict:
            selected = np.argsort(-router[0], kind="stable")[:w.selected]
            scores = np.ascontiguousarray(router[:, selected])
            final, mixed = self.experts([residual, x, inject, shared, scores,
                                         *(plane[selected] for plane in self.planes)])
            after_experts = perf_counter_ns()
            physical = np.concatenate([graph([mixed])[0][0] for graph in self.head])
            if len(physical) != len(self.tokens):
                raise ValueError("Incomplete split vocabulary")
            proposal = int(self.tokens[np.argmax(physical[self.row_ids])])
            result = proposal, final
            sample.update(experts_ns=after_experts - after_attn,
                          vocab_ns=perf_counter_ns() - after_experts, proposal=proposal)
        # Commit only after every requested output passed validation. The last
        # permitted position can never serve as a predecessor within this budget.
        if position < CACHE_LIMIT - 1:
            self.keys[:, position] = key
            self.values[:, position] = value
        self.length += 1
        sample["wall_ns"] = perf_counter_ns() - start
        self.samples.append(sample)
        return result
