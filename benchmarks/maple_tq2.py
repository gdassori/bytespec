"""Packed Q/K/V/O weight controls for the pinned Maple TQ2_0 cache entry."""
from hashlib import sha256
from pathlib import Path
from statistics import median

from benchmarks import maple_repack, maple_weights as model
from benchmarks.maple_head import FLAGS, verify_model

SOURCE = Path(__file__).with_suffix(".c").resolve()
SIZES = {"q": model.HIDDEN, "k": model.KV_HEADS * model.HEAD_DIM,
         "v": model.KV_HEADS * model.HEAD_DIM, "output": model.HIDDEN}
ROWS = model.LAYERS * sum(SIZES.values())
ROW_BYTES = (model.HIDDEN // 256) * model.BLOCK_BYTES["TQ2_0"]
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB") * 2
MODES = ("avx2_separate", "avx2_fused", "vnni_separate", "vnni_fused")


def commands(compiler, binary):
    """Use one translation unit for each ISA without link-time specialization."""
    obj = binary.with_suffix(".o")
    return [
        [compiler, *FLAGS, "-mavxvnni", "-c", str(SOURCE), "-o", str(obj)],
        [compiler, *FLAGS, "-mno-avxvnni", str(SOURCE), str(obj), "-o", str(binary)],
    ]


def spans(header, size):
    """Yield Q, K, V, O projections in layer order. GGUF offsets are data-relative."""
    base, tensors, _ = maple_repack.tensor_index(header)
    index = {t.name: t for t in tensors}
    if len(index) != len(tensors):
        raise ValueError("Duplicate tensor name")
    for layer in range(model.LAYERS):
        for kind, rows in SIZES.items():
            name = f"blk.{layer}.attn_{kind}.weight"
            t = index.get(name.encode())
            if t is None or t.kind != maple_repack.TQ2 or t.shape != (model.HIDDEN, rows):
                raise ValueError(f"Missing or invalid {name}")
            end = t.offset + rows * ROW_BYTES
            if (t.offset % 32 or base + end > size or
                    any(t.offset <= u.offset < end for u in tensors if u is not t)):
                raise ValueError(f"Invalid span for {name}")
            yield base + t.offset, rows * ROW_BYTES


def extract(source, target, size, digest, check):
    parts = list(spans(verify_model(source, size, digest, check), size))
    packed = sha256()
    with target.open("xb") as output:
        for start, length in parts:
            source.seek(start)
            data = source.read(length)
            if len(data) != length:
                raise ValueError("Truncated TQ2_0 tensor")
            output.write(data)
            packed.update(data)
            check()
    return dict(bytes=ROWS * ROW_BYTES, sha256=packed.hexdigest(), spans=parts)


def summarize(raw):
    counts = {"rows": ROWS, "checked_dots": 2 * ROWS * (model.HIDDEN // 256),
              "checked_outputs": 2 * ROWS}
    if raw["vnni"] is not True or any(type(raw[k]) is not int or raw[k] != v for k, v in counts.items()):
        raise ValueError("Missing VNNI or incomplete numerical validation")
    rounds = raw["rounds"]
    if not isinstance(rounds, list) or tuple(r["order"] for r in rounds) != ORDERS:
        raise ValueError("Unbalanced TQ2_0 trial order")
    for r in rounds:
        times = r["ns"]
        if (not isinstance(times, list) or len(times) != 4 or
                any(type(x) is not int or not 0 < x <= 150 * 10**9 for x in times)):
            raise ValueError("Invalid TQ2_0 timings")
    samples = {name: [r["ns"][i] for r in rounds] for i, name in enumerate(MODES)}
    comparisons = {}
    for a, b in ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3)):
        baseline, candidate = MODES[a], MODES[b]
        lhs, rhs = samples[baseline], samples[candidate]
        ratios = [x / y for x, y in zip(lhs, rhs)]
        comparisons[f"{baseline}_over_{candidate}"] = dict(
            paired=ratios, median_ratio=median(ratios), total_ratio=sum(lhs) / sum(rhs),
            wins=sum(x > y for x, y in zip(lhs, rhs)))
    return dict(median_ns={name: median(v) for name, v in samples.items()}, comparisons=comparisons)
