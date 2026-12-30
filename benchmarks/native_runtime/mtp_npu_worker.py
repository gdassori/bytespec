"""Isolated OpenVINO worker for the exact cached Qwen4 layer 40 front."""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.npu_probe import verified_execution
from speculative.qwen4_gguf_header import read_directory
from speculative.qwen4_mtp_front import FrontWeights, dense_reference
from speculative.qwen4_mtp_qkv import QKVWeights, build_front_qkv, dense_qkv
from speculative.qwen4_mtp_inventory import CORE_BYTES, describe_mtp
from speculative.qwen4_shared_repack import repack

TOKENS = (1, 248044)
OUTPUTS = {"ingress": 8192, "hc_mixed": 2048, "hc_inject": 4,
           "q_pre_rope": 4096, "k_pre_rope": 512, "value": 512, "raw_gate": 4096}
REPEATS = 6
# Diagnostic thresholds for this subgraph only. They do not certify logits.
MAX_RELATIVE_L2 = 0.03
MAX_SCALED_ERROR = 0.05


def _tensor_readers(stream):
    import numpy as np
    stream.seek(0)
    directory = read_directory(stream, CORE_BYTES)
    inventory = describe_mtp(directory)
    if inventory["mtp_layer"] != 40 or inventory["selected_rotated_tensors"]:
        raise ValueError("Unexpected or rotated MTP block")
    tensors = {t.name: t for t in directory.tensors}

    def read(name, kind, shape, row=None):
        t = tensors[name]
        if t.kind != kind or t.shape != shape:
            raise ValueError("Unexpected tensor geometry: " + name)
        n, offset = t.n_bytes, directory.data_base + t.offset
        if row is not None:
            if not 0 <= row < shape[1]:
                raise ValueError("Invalid token")
            n //= shape[1]
            offset += row*n
        stream.seek(offset)
        data = stream.read(n)
        if len(data) != n:
            raise ValueError("Short tensor read")
        return data

    def norm(key, size):
        return np.frombuffer(read("blk.40." + key + ".weight", 0, (size,)), "<f4")

    def packed(key, width, rows):
        raw = read("blk.40." + key + ".weight", 8, (width, rows))
        return np.frombuffer(raw, np.uint8).reshape(rows, -1)

    def embedding(token):
        raw = read("token_embd.weight", 66, (2048, 248320), token)
        blocks = np.frombuffer(repack(raw, 66), dtype=[("s", "<f2"), ("q", "i1", (32,))])
        return (blocks["q"] * blocks["s"].astype(np.float32)[:, None]).reshape(2048)

    return norm, packed, embedding, directory.metadata["qwen4exp.attention.layer_norm_rms_epsilon"]


def load_qkv_weights(stream):
    """Read the five projection tensors from a previously verified block-40 checkpoint."""
    norm, packed, _, epsilon = _tensor_readers(stream)
    weights = QKVWeights(packed("attn_q", 2048, 8192), packed("attn_k", 2048, 512),
                         packed("attn_v", 2048, 512), norm("attn_q_norm", 256),
                         norm("attn_k_norm", 256), epsilon)
    weights.geometry(2048)
    return weights


def load_weights(stream):
    import numpy as np
    norm, packed, embedding, epsilon = _tensor_readers(stream)
    weights = FrontWeights(
        norm("nextn.enorm", 2048), norm("nextn.hnorm", 8192).reshape(4, 2048),
        packed("nextn.eh_proj", 4096, 2048), norm("hc_attn_norm", 8192).reshape(4, 2048),
        packed("hc_attn_down_inject", 8192, 260), packed("hc_attn_up", 256, 8192),
        epsilon)
    cases = [(t, embedding(t)[None, :], np.stack([embedding(t+i) for i in range(1, 5)]))
             for t in TOKENS]
    if not all(np.isfinite(t).all() and np.isfinite(h).all() for _, t, h in cases):
        raise ValueError("Invalid checkpoint activations")
    return weights, cases


def compare(ref, actual):
    import numpy as np
    if ref.shape != actual.shape or not np.isfinite(ref).all() or not np.isfinite(actual).all():
        raise ValueError("Invalid MTP output")
    ref = ref.astype(np.float64)
    error = actual.astype(np.float64) - ref
    scale = float(np.max(np.abs(ref)))
    if not scale:
        raise ValueError("Degenerate control")
    relative = float(np.linalg.norm(error) / np.linalg.norm(ref))
    maximum = float(np.max(np.abs(error)))
    return {"relative_l2": relative, "max_abs_error": maximum, "reference_peak": scale,
            "passed": relative <= MAX_RELATIVE_L2 and maximum <= MAX_SCALED_ERROR * scale}


def checked_output(value, reference):
    """Check the tensor boundary on every repeat, including byte-identical reshapes."""
    import numpy as np
    current = np.asarray(value)
    if current.dtype != np.float32 or current.shape != reference.shape:
        raise ValueError("Expected matching FP32 output shape and dtype")
    return current


def save(name, array):
    raw = array.astype("<f4").tobytes()
    with Path(name + ".txt").open("xb") as f:
        f.write(base64.b64encode(raw))
    return hashlib.sha256(raw).hexdigest()


def run(path):
    import numpy as np
    import openvino as ov

    with path.open("rb") as stream:
        weights, cases = load_weights(stream)
        qkv = load_qkv_weights(stream)
    graph = build_front_qkv(weights, qkv)
    core = ov.Core()
    start = time.perf_counter()
    compiled = core.compile_model(graph, "NPU")
    compile_seconds = time.perf_counter() - start
    devices = compiled.get_property("EXECUTION_DEVICES")
    if not verified_execution("NPU", devices):
        raise RuntimeError("Expected NPU-only execution")
    request = compiled.create_infer_request()
    samples = []
    for token, embedding, hidden in cases:
        reference = dense_reference(weights, embedding, hidden)
        reference += dense_qkv(qkv, reference[1])
        inputs = [embedding, hidden]
        request.infer(inputs)
        times, errors, digests = [], {}, {}
        for i in range(REPEATS):
            start = time.perf_counter_ns()
            result = request.infer(inputs)
            times.append(time.perf_counter_ns() - start)
            if len(result) != len(OUTPUTS):
                raise ValueError("Incomplete block-40 output set")
            for k, name in enumerate(OUTPUTS):
                current = checked_output(result[k], reference[k])
                key = f"front-{token}-{name}"
                if i == 0:
                    errors[name] = compare(reference[k], current)
                    digests[name] = {"cpu": save(key+"-cpu", reference[k]),
                                     "npu": save(key+"-npu", current)}
                elif hashlib.sha256(current.astype("<f4").tobytes()).hexdigest() != digests[name]["npu"]:
                    raise ValueError("Nondeterministic NPU output")
        samples.append({"token": token, "infer_ns": times, "errors": errors, "hashes": digests})
    return {"execution_devices": [devices] if isinstance(devices, str) else list(devices),
            "device_name": str(core.get_property("NPU", "FULL_DEVICE_NAME")),
            "ov": ov.__version__, "numpy": np.__version__, "compile_seconds": compile_seconds,
            "samples": samples, "relative_l2_limit": MAX_RELATIVE_L2,
            "peak_relative_limit": MAX_SCALED_ERROR}


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), allow_nan=False))
