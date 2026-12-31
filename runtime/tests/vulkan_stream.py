"""Verify the accelerated stream against a CPU teacher, including rollback."""
from pathlib import Path
import math
import struct
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import test_native_verify as fixture
from test_native_verify import text, write_gguf


FRAME = struct.Struct("<I256f")
SINGLE = 0xFFFFFFFF


def tiered(path, meta, tensors):
    """Split fused recurrent projections and give gate/up and down independent tiers."""
    if not any(name == "token_embd.weight" for name, *_ in tensors):
        return write_gguf(path, meta, tensors)
    split = {
        "blk.0.attn_qkv_gate.weight": ("attn_qkv", "attn_gate", 64),
        "blk.0.ssm_beta_alpha.weight": ("ssm_beta", "ssm_alpha", 4),
    }
    updated = []
    for name, shape, kind, data in tensors:
        if name in split:
            a, b, rows = split[name]
            offset = rows * shape[0] * 4
            updated.append((f"blk.0.{a}.weight", (shape[0], rows), kind, data[:offset]))
            updated.append((f"blk.0.{b}.weight", (shape[0], shape[1] - rows), kind, data[offset:]))
        elif name.endswith("_exps.weight"):
            step = len(data) // 3
            lo, hi = ([1], [0, 2]) if "down" in name else ([2, 0], [1])
            for ids, suffix in ((hi, "_hi"), (lo, "")):
                weight = name.removesuffix(".weight") + suffix + ".weight"
                raw = b"".join(data[i * step:(i + 1) * step] for i in ids)
                updated.append((weight, (*shape[:2], len(ids)), kind, raw))
        else:
            updated.append((name, shape, kind, data))
    maps = {
        "down_map_lo": (-1, 0, -1), "down_map_hi": (0, -1, 1),
        "gu_map_lo": (1, -1, 0), "gu_map_hi": (-1, 0, -1),
    }
    for layer, (kind, fmt) in enumerate(((26, "<3i"), (0, "<3f"))):
        for name, ids in maps.items():
            updated.append((f"blk.{layer}.ffn_{name}.weight", (1, 3), kind, struct.pack(fmt, *ids)))

    # Apply signed block transforms to both tiers and grouped recurrent V heads.
    def field(key, kind, value):
        meta.append(text("prism.hadamard." + key) + struct.pack("<I", kind) + value)

    field("axis", 8, text("input-last-dimension"))
    field("transform", 8, text("normalized-sylvester-walsh-hadamard"))
    field("sign_mode", 8, text("explicit"))
    field("version", 4, struct.pack("<I", 3))
    field("block_size", 4, struct.pack("<I", 16))
    field("gdn_v_grouped", 7, b"\1")
    names = [n for n, *_ in updated if "exps" in n or "ssm_out" in n or "attn_qkv" in n]
    field("weight_names", 9, struct.pack("<IQ", 8, len(names)) + b"".join(map(text, names)))
    field("sign_widths", 9, struct.pack("<IQii", 5, 2, 32, 128))
    field("sign_values", 9, struct.pack("<IQ160i", 5, 160, *([1, -1, -1, 1] * 40)))
    write_gguf(path, meta, updated)


def run(exe, core, table, requests):
    data = b"".join(struct.pack("<II", *pair) for pair in requests)
    result = subprocess.run([exe, core, table, "pair"], input=data, capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"{exe} exited {result.returncode}: {result.stderr.decode(errors='replace')}")
    return list(FRAME.iter_unpack(result.stdout))


def compare(actual, expected, label):
    if len(actual) != len(expected):
        raise AssertionError(f"{label}: got {len(actual)} frames, expected {len(expected)}")
    maximum = 0.0
    for pos, (got, ref) in enumerate(zip(actual, expected)):
        if got[0] != ref[0]:
            raise AssertionError(f"{label}: token {pos} is {got[0]}, expected {ref[0]}")
        for lane, (x, y) in enumerate(zip(got[1:], ref[1:])):
            if not math.isclose(x, y, rel_tol=2e-4, abs_tol=2e-5) or not math.isfinite(x):
                raise AssertionError(f"{label}: hidden[{pos}, {lane}] is {x}, expected {y}")
            maximum = max(maximum, abs(x - y))
    print(f"{label}: {len(actual)} greedy IDs matched, max hidden error {maximum:.8g}")


def check(cpu, gpu, folder):
    core, table = folder / "core.gguf", folder / "table.gguf"
    fixture.checkpoint(core, table)
    # Non-greedy inputs force distinct prefixes. Each rejected candidate
    # must leave every cache and recurrent state ready for the next request.
    serial = [(7, SINGLE)]
    pairs = serial.copy()
    for i, token in enumerate([1, 4, 6, 2, 3, 0, 5, 2, 1, 6, 4]):
        serial.append((token, SINGLE))
        prediction = run(cpu, core, table, serial)[-1][0]
        if i % 2 == 0:
            pairs.append((token, prediction))
            serial.append((prediction, SINGLE))
        else:
            pairs.append((token, (prediction + 1) % 8))
    teacher = run(cpu, core, table, serial)
    if len(teacher) != len(serial):
        raise AssertionError("Incomplete CPU teacher output")
    single = run(gpu, core, table, serial)
    batched = run(gpu, core, table, pairs)
    compare(single, teacher, "Vulkan serial vs CPU")
    compare(batched, teacher, "Vulkan paired vs CPU")
    compare(batched, single, "Vulkan paired vs serial")


def malformed(gpu, folder):
    # Only the valid warm-up preceding an invalid draft can produce output.
    for data, expected, frames in (
        (struct.pack("<I", 7), b"Malformed Vulkan request", 0),
        (struct.pack("<II", 7, 1), b"Invalid Vulkan request position", 0),
        (struct.pack("<4I", 7, SINGLE, 3, 8), b"Invalid token", 1),
    ):
        result = subprocess.run([gpu, folder / "core.gguf", folder / "table.gguf", "pair"],
                                input=data, capture_output=True, timeout=120)
        if result.returncode != 1 or expected not in result.stderr or len(result.stdout) != frames * FRAME.size:
            raise AssertionError(f"Incorrect malformed request handling: {result.returncode}, {result.stderr}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        print("Combined projections")
        check(sys.argv[1], sys.argv[2], folder)
        print("Split projections, tiered experts and signed PRISM")
        with patch.object(fixture, "write_gguf", tiered):
            check(sys.argv[1], sys.argv[2], folder)
        malformed(sys.argv[2], folder)
