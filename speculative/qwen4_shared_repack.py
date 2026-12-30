"""Lossless U27_1/U81_1 to standard Q8_0 (pinned TernaryNet layouts).

Preserve the existing binary16 scale verbatim, repeat it for each of the
four 32-weight Q8_0 blocks, and combine balanced trits into signed i8
codes. No requantization, rounding, NumPy or native dependency.
"""
from speculative.qwen4_gguf_header import TYPES

_PARTS = ((2, 3, *range(4, 28)), (52, 53, *range(28, 52)),
          (54, 55, *range(56, 80)), (104, 105, *range(80, 104)))
_TRITS = tuple(bytes(((x * 3**d) & 255) * 3 >> 8 for x in range(256))
               for d in range(5))


def _slot(i):
    c, remainder = divmod(i, 32)
    j, k = divmod(remainder, 4)
    if j < 5:
        return 2 + 4*c + k, j
    if j < 7:
        return 18 + 2*c + j - 5, k
    if k < 2:
        return 18 + 2*c + k, 4
    return c//2, 2*(c%2) + k - 2


def repack(raw, kind):
    """Convert a bounded sequence of entire source blocks to Q8_0 bytes."""
    if kind not in (66, 68):
        raise ValueError("Expected U27_1 or U81_1")
    if not isinstance(raw, bytes):
        raise TypeError("Expected packed bytes")
    size = TYPES[kind][2]
    count, rest = divmod(len(raw), size)
    if rest or count > 65536:
        raise ValueError("Invalid or oversized conversion chunk")
    if not count:
        return b""
    parts = _PARTS[:3 if kind == 66 else 4]
    bias = 13 if kind == 66 else 40
    encode_signed = bytes((x - bias) & 255 for x in range(256))
    out = bytearray(count * 136)
    for block in range(4):
        out[34*block::136] = raw[0::size]
        out[34*block+1::136] = raw[1::size]
    for i in range(128):
        byte, digit = _slot(i)
        unsigned = 0
        for part in parts:
            trits = raw[part[byte]::size].translate(_TRITS[digit])
            # The highest partial sum is 80; multiplication cannot cross bytes.
            unsigned = 3*unsigned + int.from_bytes(trits, "little")
        codes = unsigned.to_bytes(count, "little").translate(encode_signed)
        block, position = divmod(i, 32)
        out[34*block+2+position::136] = codes
    return bytes(out)
