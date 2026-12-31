"""Prepare the physical Qwen4 low vocabulary shard for a 16-lane iGPU projection."""
import math
from pathlib import Path
import struct

from speculative.qwen4_gguf_header import read_directory
from speculative.qwen4_shared_repack import repack

ROWS = 207360
WIDTH = 2048
BLOCKS = WIDTH // 128
CHUNK_ROWS = 1024
NAME = "output_lo.weight"
# Signed U27 coefficients are in [-13, 13]. Bias before splitting into 4+1 bits.
_BIAS = bytes((i + 13) & 255 for i in range(256))
_Q8 = struct.Struct("<e32b")


def _activation():
    """Deterministic signed odd eighths, exactly representable in binary32."""
    state = 165
    values = []
    for _ in range(WIDTH):
        state = (1664525 * state + 1013904223) & 0xffffffff
        values.append((2 * (state >> 29) - 7) / 8)
    return values


def _reference(row, x):
    """Independent scalar dot product from the original Q8_0 row order."""
    terms = []
    for group, (scale, *codes) in enumerate(_Q8.iter_unpack(row)):
        if not math.isfinite(scale):
            raise ValueError("Nonfinite vocabulary scale")
        terms.extend(scale * value * x[32 * group + i] for i, value in enumerate(codes))
    return math.fsum(terms)


def _pack(q8, start, low, high, scales):
    """Transpose one chunk into lane-major uint32 nibbles and uint8 high bits."""
    count, rest = divmod(len(q8), 136)
    if not count or rest:
        raise ValueError("Expected complete 128-element blocks")
    end = start + count
    # Each source scale is repeated four times in the lossless Q8_0 bridge.
    fp16 = bytearray(2 * count)
    fp16[::2], fp16[1::2] = q8[::136], q8[1::136]
    values = [value for value, in struct.iter_unpack("<e", fp16)]
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite vocabulary scale")
    scales[4 * start:4 * end] = struct.pack(f"<{count}f", *values)

    # Operate on one column across the whole chunk at a time. The masks keep
    # shifts local to each byte, so neighboring blocks cannot contaminate it.
    ones = int.from_bytes(b"\x01" * count, "little")
    nibbles = 15 * ones
    for lane in range(16):
        upper = 0
        for group in range(4):
            pos = 34 * group + 2 + lane
            a = int.from_bytes(q8[pos::136].translate(_BIAS), "little")
            b = int.from_bytes(q8[pos + 16::136].translate(_BIAS), "little")
            pair = (a & nibbles) | ((b & nibbles) << 4)
            upper |= (((a >> 4) & ones) | (((b >> 4) & ones) << 1)) << (2 * group)
            low[64 * start + 4 * lane + group:64 * end:64] = pair.to_bytes(count, "little")
        high[16 * start + lane:16 * end:16] = upper.to_bytes(count, "little")


def load(core_path, check=lambda: None):
    """Read only output_lo.weight from a caller-verified core, in bounded chunks."""
    with Path(core_path).open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(0)
        directory = read_directory(stream, size, check)
        tensor = next((t for t in directory.tensors if t.name == NAME), None)
        if tensor is None or tensor.kind != 66 or tensor.shape != (WIDTH, ROWS):
            raise ValueError("Expected Qwen4 output_lo.weight U27_1 geometry")
        stream.seek(directory.data_base + tensor.offset)
        blocks = ROWS * BLOCKS
        low, high, scales = bytearray(64 * blocks), bytearray(16 * blocks), bytearray(4 * blocks)
        x = _activation()
        # Include the first and last rows and span all regions of the shard.
        sample = sorted({i * (ROWS - 1) // 127 for i in range(128)})
        references = {}
        for first in range(0, ROWS, CHUNK_ROWS):
            check()
            rows = min(CHUNK_ROWS, ROWS - first)
            size = rows * BLOCKS * 80
            raw = stream.read(size)
            if len(raw) != size:
                raise ValueError("Truncated low vocabulary shard")
            q8 = repack(raw, 66)
            for row in sample:
                if first <= row < first + rows:
                    offset = (row - first) * BLOCKS * 136
                    references[row] = _reference(q8[offset:offset + BLOCKS * 136], x)
            _pack(q8, first * BLOCKS, low, high, scales)
        return low, high, scales, bytearray(struct.pack(f"<{WIDTH}f", *x)), references
