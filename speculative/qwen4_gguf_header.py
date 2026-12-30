"""Bounded read-only GGUF v3 directory reader for the pinned Qwen4 core.

No weight bytes are decoded or copied. The quant type sizes are from
TernaryNet/llama.cpp 7e927804233956317cd350fb9cc5d4f6e2ee5cb4.
This adapter allows guarded metadata inventory without installing packages.
"""
from math import prod
import struct
from types import SimpleNamespace

# GGML type ID: (name, elements per block, bytes per block).
TYPES = {
    0:("F32",1,4), 1:("F16",1,2), 2:("Q4_0",32,18), 3:("Q4_1",32,20),
    6:("Q5_0",32,22), 7:("Q5_1",32,24), 8:("Q8_0",32,34), 9:("Q8_1",32,36),
    10:("Q2_K",256,84), 11:("Q3_K",256,110), 12:("Q4_K",256,144),
    13:("Q5_K",256,176), 14:("Q6_K",256,210), 15:("Q8_K",256,292),
    16:("IQ2_XXS",256,66), 17:("IQ2_XS",256,74), 18:("IQ3_XXS",256,98),
    19:("IQ1_S",256,50), 20:("IQ4_NL",32,18), 21:("IQ3_S",256,110),
    22:("IQ2_S",256,82), 23:("IQ4_XS",256,136), 24:("I8",1,1),
    25:("I16",1,2), 26:("I32",1,4), 27:("I64",1,8), 28:("F64",1,8),
    29:("IQ1_M",256,56), 30:("BF16",1,2), 34:("TQ1_0",256,54),
    35:("TQ2_0",256,66), 39:("MXFP4",32,17), 40:("NVFP4",64,36),
    41:("Q1_0",128,18), 42:("Q2_0",64,18), 43:("F8_E4M3",1,1),
    60:("P5_0",64,24), 63:("T3_1",128,28), 64:("P5_1",128,40),
    65:("U9_1",128,54), 66:("U27_1",128,80), 67:("T3_2",512,108),
    68:("U81_1",128,108), 69:("T3_3",128,30),
}
SCALAR = {0:"B", 1:"b", 2:"H", 3:"h", 4:"I", 5:"i", 6:"f",
          7:"?", 10:"Q", 11:"q", 12:"d"}
CAP = 128 * 1024**2


def read_directory(stream, file_size, check=lambda: None):
    """Read only metadata; bound sizes, offsets and selected field arrays."""
    limit = min(file_size, CAP)
    fields, tensors, metadata_spans = {}, [], {}
    seen = set()

    def take(n, keep=True):
        if n < 0 or n > limit - stream.tell():
            raise ValueError("GGUF directory exceeds bounds")
        if not keep:
            stream.seek(n, 1)
            return None
        data = stream.read(n)
        if len(data) != n:
            raise ValueError("Truncated GGUF directory")
        return data

    def scalar(kind):
        fmt = "<" + SCALAR[kind]
        return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

    def string(keep=True):
        length = scalar(10)
        if length > 16 * 1024**2 or (keep and length > 4096):
            raise ValueError("Unexpected GGUF string length")
        value = take(length, keep)
        return value.decode("utf-8") if keep else None

    def value(kind, keep):
        if kind == 8:
            return string(keep)
        if kind in SCALAR:
            if keep:
                return scalar(kind)
            take(struct.calcsize("<" + SCALAR[kind]), False)
            return None
        if kind != 9:
            raise ValueError("Unknown GGUF metadata type")
        elem, count = scalar(4), scalar(10)
        if count > 2_000_000 or (keep and count > 100_000):
            raise ValueError("Unexpected GGUF array length")
        if elem in SCALAR and not keep:
            take(count * struct.calcsize("<" + SCALAR[elem]), False)
            return None
        if elem not in SCALAR and elem != 8:
            raise ValueError("Unsupported GGUF array type")
        out = [] if keep else None
        for i in range(count):
            if i % 8192 == 0:
                check()
            item = value(elem, keep)
            if keep:
                out.append(item)
        return out

    if take(4) != b"GGUF" or scalar(4) != 3:
        raise ValueError("Expected little-endian GGUF v3")
    nt, nf = scalar(10), scalar(10)
    if not 0 < nt <= 20000 or nf > 20000:
        raise ValueError("Unexpected GGUF directory counts")
    for i in range(nf):
        if i % 64 == 0:
            check()
        start = stream.tell()
        key = string()
        if key in seen:
            raise ValueError("Duplicate metadata key")
        seen.add(key)
        kind = scalar(4)
        keep = key in ("general.architecture", "general.alignment") or key.startswith(
            ("qwen4exp.", "prism.hadamard."))
        result = value(kind, keep)
        metadata_spans[key] = (start, stream.tell())
        if keep:
            fields[key] = SimpleNamespace(contents=lambda v=result: v)
    alignment = fields.get("general.alignment", SimpleNamespace(contents=lambda: 32)).contents()
    if type(alignment) is not int or not 1 <= alignment <= 4096 or alignment & (alignment - 1):
        raise ValueError("Invalid GGUF alignment")
    spans = []
    names = set()
    for i in range(nt):
        if i % 128 == 0:
            check()
        name, rank = string(), scalar(4)
        if not name or name in names or not 1 <= rank <= 4:
            raise ValueError("Invalid GGUF tensor directory entry")
        names.add(name)
        shape = tuple(scalar(10) for _ in range(rank))
        kind, offset = scalar(4), scalar(10)
        if kind not in TYPES or min(shape) < 1 or offset % alignment:
            raise ValueError("Invalid GGUF tensor type, shape or offset")
        typ, block, size = TYPES[kind]
        if shape[0] % block:
            raise ValueError("Partial GGUF quantized row")
        nbytes = prod(shape) // block * size
        if nbytes > file_size:
            raise ValueError("GGUF tensor exceeds file size")
        tensors.append(SimpleNamespace(name=name, shape=shape, n_bytes=nbytes,
                                       tensor_type=SimpleNamespace(name=typ), offset=offset, kind=kind))
        spans.append((offset, offset + nbytes))
    base = (stream.tell() + alignment - 1) // alignment * alignment
    last = 0
    for lo, hi in sorted(spans):
        if lo < last or base + hi > file_size:
            raise ValueError("Overlapping or truncated GGUF tensor data")
        last = hi
    check()
    return SimpleNamespace(tensors=tensors, get_field=fields.get,
                           metadata={k: v.contents() for k, v in fields.items()},
                           metadata_spans=metadata_spans, data_base=base, alignment=alignment)
