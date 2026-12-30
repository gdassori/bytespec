"""Paired AVX2 projection on Maple's packed output.weight and two int8 vectors."""
from __future__ import annotations

import hashlib
from pathlib import Path
from statistics import median

from benchmarks import maple_repack, maple_weights

SOURCE = Path(__file__).with_suffix(".c").resolve()
FLAGS = ("-O3", "-std=c11", "-ffp-contract=off", "-mavx2", "-mf16c", "-Wall", "-Wextra", "-Werror")
Q4_K = 12
ORDERS = ("AB", "BA") * 4


def head_offset(header, file_size):
    base, tensors, _ = maple_repack.tensor_index(header)
    heads = [t for t in tensors if t.name == b"output.weight"]
    if len(heads) != 1:
        raise ValueError("Expected exactly one output.weight")
    head = heads[0]
    if head.kind != Q4_K or head.shape != (maple_weights.HIDDEN, maple_weights.VOCAB):
        raise ValueError("Unexpected Maple Q4_K head type or dimensions")
    end = head.offset + maple_weights.HEAD_BYTES
    if head.offset % 32 or base + end > file_size:
        raise ValueError("Misaligned or truncated Maple projection")
    if any(head.offset <= t.offset < end for t in tensors if t is not head):
        raise ValueError("Another tensor starts inside output.weight")
    return base + head.offset


def verify_model(source, size, digest, check):
    """Verify the complete pinned file and extract from the same open descriptor."""
    model = hashlib.sha256()
    copied = 0
    while chunk := source.read(8 * 1024**2):
        copied += len(chunk)
        if copied > size:
            raise ValueError("Oversized Maple file")
        model.update(chunk)
        if copied % (256 * 1024**2) == 0:
            check()
    check()
    if copied != size or model.hexdigest() != digest:
        raise ValueError("Maple size or digest mismatch")
    source.seek(0)
    return source.read(16 * 1024**2)


def extract(source, target, size, digest, check):
    offset = head_offset(verify_model(source, size, digest, check), size)
    source.seek(offset)
    head = hashlib.sha256()
    left = maple_weights.HEAD_BYTES
    with target.open("xb") as output:
        while left:
            chunk = source.read(min(left, 8 * 1024**2))
            if not chunk:
                raise ValueError("Truncated projection")
            output.write(chunk)
            head.update(chunk)
            left -= len(chunk)
            check()
    return {"offset": offset, "bytes": maple_weights.HEAD_BYTES, "sha256": head.hexdigest()}


def summarize(raw):
    """Both timed paths produce two output vectors. Ratios above one favor fusion."""
    if (type(raw["rows"]) is not int or type(raw["verified_values_per_path"]) is not int
            or raw["rows"] != maple_weights.VOCAB
            or raw["verified_values_per_path"] != 2 * maple_weights.VOCAB):
        raise ValueError("Incomplete output coverage")
    pairs = raw["pairs"]
    if not isinstance(pairs, list) or tuple(p["order"] for p in pairs) != ORDERS:
        raise ValueError("Incomplete or reordered projection pairs")
    separate = [p["separate_ns"] for p in pairs]
    fused = [p["fused_ns"] for p in pairs]
    if any(type(t) is not int or not 0 < t <= 150 * 10**9 for t in separate + fused):
        raise ValueError("Invalid projection duration")
    ratios = [a / b for a, b in zip(separate, fused)]
    return {"paired_ratios": ratios, "median_ratio": median(ratios),
            "total_ratio": sum(separate) / sum(fused),
            "wins": sum(a > b for a, b in zip(separate, fused)),
            "separate_median_ns": median(separate), "fused_median_ns": median(fused),
            "ab_median_ratio": median(ratios[::2]), "ba_median_ratio": median(ratios[1::2])}
