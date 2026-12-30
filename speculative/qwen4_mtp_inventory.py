"""Read-only inventory of the exact T-Qwen4 core GGUF from GUI-225.

No model loading, accelerator access, or conversion. Use the pinned
TernaryNet gguf-py reader (7e927804233956317cd350fb9cc5d4f6e2ee5cb4).
The reported formats are inventory, not device capability evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

PIN = "7e927804233956317cd350fb9cc5d4f6e2ee5cb4"
CORE_SHA256 = "d175eb2e45806fc09daa81bba28b6c91bf854e6ecc4f58b9285d25f68bb2dfef"
CORE_BYTES = 11052561504
_T3 = {"T3_1", "T3_2", "T3_3"}
_OV_TYPES = {"F32", "F16", "BF16", "I64", "I32", "Q4_0", "Q4_1",
             "Q4_K", "Q5_0", "Q5_1", "Q5_K", "Q8_0", "Q6_K", "MXFP4"}


def _field(reader, key, default=None):
    field = reader.get_field(key)
    return default if field is None else field.contents()


def describe_mtp(reader):
    """Describe only MTP block and shared token/output tensors."""
    if _field(reader, "general.architecture") != "qwen4exp":
        raise ValueError("Expected qwen4exp architecture")
    count = _field(reader, "qwen4exp.block_count")
    nextn = _field(reader, "qwen4exp.nextn_predict_layers")
    if type(count) is not int or count < 2 or type(nextn) is not int or nextn != 1:
        raise ValueError("Expected one trained MTP block")
    layer = count - 1
    prefix = f"blk.{layer}."
    by_name = {t.name: t for t in reader.tensors}
    if len(by_name) != len(reader.tensors):
        raise ValueError("Duplicate tensor names")
    required = {prefix + "nextn." + k + ".weight" for k in
                ("eh_proj", "enorm", "hnorm", "hc_head_norm", "hc_head_down", "hc_head_up")}
    required.add("token_embd.weight")
    split = {"output_hi.weight", "output_lo.weight", "output_inv_perm"}
    present = split & by_name.keys()
    if present:
        if present != split or "output.weight" in by_name:
            raise ValueError("Incomplete or ambiguous split vocabulary head")
        required |= split
        output = "split"
    elif "output.weight" in by_name:
        required.add("output.weight")
        output = "separate"
    else:
        output = "tied_token_embedding"
    if not required.issubset(by_name):
        raise ValueError("Missing required trained MTP tensors: " +
                         ", ".join(sorted(required - by_name.keys())))
    selected = sorted(required | {n for n in by_name if n.startswith(prefix)})
    p = "prism.hadamard."
    names = _field(reader, p + "weight_names", [])
    inverse = _field(reader, p + "inverse_weight_names", [])
    version = _field(reader, p + "version")
    if (not isinstance(names, list) or not isinstance(inverse, list)
            or any(not isinstance(n, str) for n in names + inverse)):
        raise ValueError("Invalid rotation name metadata")
    rows = []
    for name in selected:
        t = by_name[name]
        typ = t.tensor_type.name
        shape = [int(x) for x in t.shape]
        nbytes = int(t.n_bytes)
        if not shape or min(shape) <= 0 or nbytes <= 0:
            raise ValueError("Invalid tensor dimensions")
        rows.append({"name": name, "type": typ, "ggml_shape": shape,
                     "packed_bytes": nbytes, "forward_rotation": name in names,
                     "inverse_rotation": name in inverse,
                     "listed_in_native_ov_type_predicate": typ in _OV_TYPES,
                     "t3_bridge_available": typ in _T3})
    return {"architecture": "qwen4exp", "mtp_layer": layer,
            "output_mode": output, "selected_tensors": rows,
            "packed_bytes": sum(r["packed_bytes"] for r in rows),
            "format_counts": dict(Counter(r["type"] for r in rows)),
            "rotation_version": version,
            "selected_rotated_tensors": [r["name"] for r in rows
                                         if r["forward_rotation"] or r["inverse_rotation"]],
            "native_ov_unlisted_tensors": [r["name"] for r in rows
                                           if not r["listed_in_native_ov_type_predicate"]],
            "scope": "mtp_tensor_inventory_only", "execution_verified": False}


def _file_identity(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def inspect_core(path, runtime):
    path, runtime = Path(path).resolve(strict=True), Path(runtime).resolve(strict=True)
    before = _file_identity(path)
    if not path.is_file() or before[2] != CORE_BYTES:
        raise ValueError("Expected exact GUI-225 core file size")
    rev = subprocess.check_output(["git", "-C", str(runtime), "rev-parse", "HEAD"],
                                  text=True).strip()
    clean = subprocess.check_output(["git", "-C", str(runtime), "status", "--porcelain",
                                     "--untracked-files=all", "--", "gguf-py"], text=True)
    if rev != PIN or clean:
        raise ValueError("Expected unmodified pinned gguf-py source")
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != CORE_SHA256 or _file_identity(path) != before:
        raise ValueError("Core checkpoint fingerprint mismatch")
    if "gguf" in sys.modules:
        raise RuntimeError("Run inventory in a fresh interpreter")
    sys.path.insert(0, str(runtime / "gguf-py"))
    try:
        from gguf import GGUFReader
        reader = GGUFReader(path, mode="r")
        report = describe_mtp(reader)
    finally:
        sys.path.pop(0)
    if _file_identity(path) != before:
        raise ValueError("Core checkpoint changed during inventory")
    return {**report, "core_sha256": actual, "core_bytes": before[2],
            "gguf_reader_source": PIN}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(inspect_core(args.core, args.runtime), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
