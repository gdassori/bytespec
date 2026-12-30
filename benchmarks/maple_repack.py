"""Repack the pinned Maple TQ1_0 file locally. Publication requires the TQ2_0 pin."""
from math import prod
import struct
from typing import NamedTuple

# GGML block layouts from ggml-quants.c, llama.cpp b13810. The final two
# bytes in either format are the original binary16 scale, copied verbatim.
TQ1, TQ2 = 34, 35
BLOCK, SRC, DST = 256, 54, 66
TRITS = tuple(bytes(((x * 3**digit) % 256) * 3 // 256 for x in range(256))
              for digit in range(5))


def lane(i):
    """Return the TQ1 byte index and base-three digit for logical weight i."""
    if i < 160:
        return i % 32, i // 32
    if i < 240:
        return 32 + (i - 160) % 16, (i - 160) // 16
    return 48 + i % 4, (i - 240) // 4


def blocks(raw):
    """Pack two groups of four 32-wide planes across many blocks at once."""
    count, remainder = divmod(len(raw), SRC)
    if remainder:
        raise ValueError("Truncated TQ1 block")
    out = bytearray(count * DST)
    for column in range(64):
        first = (column // 32) * 128 + column % 32
        packed = 0
        for plane in range(4):
            offset, digit = lane(first + 32 * plane)
            values = raw[offset::SRC].translate(TRITS[digit])
            # Each byte is in 0..2. Shifting by at most six cannot cross lanes.
            packed |= int.from_bytes(values, "little") << (2 * plane)
        out[column::DST] = packed.to_bytes(count, "little")
    out[64::DST] = raw[52::SRC]
    out[65::DST] = raw[53::SRC]
    return out


class Tensor(NamedTuple):
    offset: int
    kind: int
    shape: tuple[int, ...]
    field: int
    name: bytes


def tensor_index(header):
    """Read a bounded GGUF v3 directory without editing the source bytes."""
    pos = 0

    def take(n):
        nonlocal pos
        if pos + n > len(header):
            raise ValueError("Truncated GGUF metadata")
        pos += n
        return pos - n

    def integer(width):
        return struct.unpack_from("<I" if width == 4 else "<Q", header, take(width))[0]

    def string():
        start = take(integer(8))
        return header[start:pos]

    if len(header) < 24 or header[:4] != b"GGUF" or struct.unpack_from("<I", header, 4)[0] != 3:
        raise ValueError("Expected GGUF v3")
    pos = 8
    tensors, fields = integer(8), integer(8)
    if tensors > 4096 or fields > 4096:
        raise ValueError("Unexpected Maple directory size")
    widths = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)
    file_types = []
    for _ in range(fields):
        key, kind = string(), integer(4)
        if key == b"general.file_type" and kind == 4:
            if integer(4) == 36:
                file_types.append(pos - 4)
            continue
        if key == b"general.alignment":
            if kind != 4 or integer(4) != 32:
                raise ValueError("Unexpected alignment")
            continue
        count = 1
        if kind == 9:
            kind, count = integer(4), integer(8)
        if kind == 8:
            for _ in range(count):
                take(integer(8))
        elif kind < len(widths) and widths[kind]:
            take(count * widths[kind])
        else:
            raise ValueError("Unsupported GGUF value")

    entries = []
    for _ in range(tensors):
        name = bytes(string())
        dims = integer(4)
        if not 1 <= dims <= 4:
            raise ValueError("Unexpected dimension count")
        shape = tuple(integer(8) for _ in range(dims))
        kind, offset = integer(4), integer(8)
        entries.append(Tensor(offset, kind, shape, pos - 12, name))

    base = (pos + 31) // 32 * 32
    take(base - pos)
    return base, entries, file_types


def directory(header):
    """Patch a bounded GGUF v3 header and return source offsets of ternary spans."""
    base, entries, file_types = tensor_index(header)
    for position in file_types:
        struct.pack_into("<I", header, position, 37)
    spans = []
    delta = 0
    for offset, kind, shape, field, _ in sorted(entries):
        struct.pack_into("<Q", header, field + 4, offset + delta)
        if kind == TQ1:
            count, tail = divmod(prod(shape), BLOCK)
            if tail or not count or count * SRC % 32 or count * DST % 32:
                raise ValueError("Unexpected Maple block alignment")
            struct.pack_into("<I", header, field, TQ2)
            spans.append((base + offset, count * SRC))
            delta += count * (DST - SRC)
    return header[:base], spans, delta


def repack(source, target, size, check):
    """Stream only known tensor ranges through the repacker, preserving other bytes."""
    with source.open("rb") as src:
        header, spans, delta = directory(bytearray(src.read(16 * 1024**2)))
        end = source.stat().st_size
        if end + delta != size or len(spans) != 168:
            raise ValueError("Unexpected Maple tensor inventory")
        src.seek(len(header))
        with target.open("wb") as dst:
            dst.write(header)

            def transfer(n, ternary=False):
                if n < 0 or src.tell() + n > end:
                    raise ValueError("Invalid Maple span")
                step = SRC * 16384 if ternary else 4 * 1024**2
                while n:
                    amount = min(step, n)
                    data = src.read(amount)
                    if len(data) != amount:
                        raise ValueError("Truncated GGUF")
                    dst.write(blocks(data) if ternary else data)
                    n -= amount
                    check()

            for start, n in spans:
                transfer(start - src.tell())
                transfer(n, True)
            transfer(end - src.tell())
    return len(header)
