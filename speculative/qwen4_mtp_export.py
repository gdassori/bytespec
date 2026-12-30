"""Export the exact Qwen4 MTP block to an ordinary Q8_0 GGUF.

The shared vocabulary tensors are losslessly repacked; the trained layer
is copied byte for byte. This is not proof of OpenVINO device execution.
"""
from array import array
import hashlib
from math import prod
import os
from pathlib import Path
import struct
import sys
import tempfile

from speculative.qwen4_gguf_header import TYPES, read_directory
from speculative.qwen4_mtp_inventory import CORE_BYTES, CORE_SHA256, describe_mtp
from speculative.qwen4_shared_repack import repack


def _string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _align(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def _read(source, offset, size):
    source.seek(offset)
    data = source.read(size)
    if len(data) != size:
        raise ValueError("Truncated source")
    return data


def _copy(source, target, src, dst, size, check):
    for i in range(0, size, 1024 * 1024):
        check()
        target.seek(dst+i)
        target.write(_read(source, src+i, min(size-i, 1024*1024)))


def _export(source, target, directory, check):
    inventory = describe_mtp(directory)
    if inventory["output_mode"] != "split" or inventory["selected_rotated_tensors"]:
        raise ValueError("Expected unrotated split MTP head")
    by_name = {t.name: t for t in directory.tensors}
    emb = by_name["token_embd.weight"]
    hi, lo = by_name["output_hi.weight"], by_name["output_lo.weight"]
    perm = by_name["output_inv_perm"]
    width, vocab = emb.shape
    if (emb.kind, hi.kind, lo.kind, perm.kind) != (66, 68, 66, 26):
        raise ValueError("Unexpected shared tensor formats")
    if width % 128 or vocab > 1_000_000:
        raise ValueError("Unexpected shared tensor geometry")
    rows = array("i")
    if rows.itemsize != 4:
        raise ValueError("Expected 32-bit permutation integers")
    rows.frombytes(_read(source, directory.data_base+perm.offset, perm.n_bytes))
    if sys.byteorder != "little":
        rows.byteswap()
    inverse = array("i", [-1]) * vocab
    for token, row in enumerate(rows):
        if not 0 <= row < vocab or inverse[row] != -1:
            raise ValueError("Output permutation is not bijective")
        inverse[row] = token
    check()
    entries = []
    excluded = {"output_hi.weight", "output_lo.weight", "output_inv_perm"}
    for item in inventory["selected_tensors"]:
        name = item["name"]
        if name in excluded:
            continue
        t = by_name[name]
        kind = 8 if t is emb else t.kind
        if kind not in (0, 8):
            raise ValueError("Unexpected trained MTP tensor format")
        entries.append((name, t.shape, kind, t))
    entries.append(("output.weight", emb.shape, 8, None))
    alignment = directory.alignment
    # Strip metadata only for absent source trunk, split shards and rotations.
    def retain(k):
        return not (k.startswith(("split.", "prism.hadamard.", "qwen4exp.ple."))
                    or k == "qwen4exp.embedding_length_per_layer_input")
    fields = [(k, span) for k, span in directory.metadata_spans.items() if retain(k)]
    if "general.file_type" not in directory.metadata_spans:
        fields.append(("general.file_type", None))
    target.write(struct.pack("<4sIQQ", b"GGUF", 3, len(entries), len(fields)))
    for key, span in fields:
        if key == "general.file_type":
            # LLAMA_FTYPE_MOSTLY_Q8_0 = 7.
            target.write(_string(key) + struct.pack("<II", 4, 7))
        else:
            _copy(source, target, span[0], target.tell(), span[1]-span[0], check)
    offsets = {}
    end = 0
    for name, shape, kind, original in entries:
        end = _align(end, alignment)
        offsets[name] = end
        target.write(_string(name) + struct.pack("<I", len(shape)))
        target.write(struct.pack("<" + "Q"*len(shape), *shape))
        target.write(struct.pack("<IQ", kind, end))
        _, block, size = TYPES[kind]
        end += prod(shape)//block*size
    base = _align(target.tell(), alignment)
    target.truncate(base+end)
    row_bytes = width//32*34

    def repack_rows(t, start, dest, reorder=False):
        packed_row = width//128*TYPES[t.kind][2]
        chunk = min(128, 65536//(width//128))
        if chunk < 1:
            raise ValueError("Unsupported embedding width")
        for i in range(0, t.shape[1], chunk):
            check()
            n = min(chunk, t.shape[1]-i)
            data = repack(_read(source, directory.data_base+t.offset+i*packed_row,
                                n*packed_row), t.kind)
            if reorder:
                for j in range(n):
                    target.seek(dest+inverse[start+i+j]*row_bytes)
                    target.write(data[j*row_bytes:(j+1)*row_bytes])
            else:
                target.seek(dest+i*row_bytes)
                target.write(data)

    for name, shape, kind, original in entries:
        dest = base+offsets[name]
        if original is emb:
            repack_rows(emb, 0, dest)
        elif original is None:
            # The original ggml_concat_gather0 consumes [hi | lo].
            repack_rows(hi, 0, dest, True)
            repack_rows(lo, hi.shape[1], dest, True)
        else:
            _copy(source, target, directory.data_base+original.offset,
                  dest, original.n_bytes, check)
    check()
    target.flush()
    target.seek(0)
    exported = read_directory(target, base+end, check)
    if len(exported.tensors) != len(entries):
        raise ValueError("Exported directory mismatch")
    return {"bytes": base+end, "tensors": len(entries),
            "mtp_layer": inventory["mtp_layer"], "vocab": vocab,
            "execution_verified": False}


def _fingerprint(stream, check):
    digest = hashlib.sha256()
    stream.seek(0)
    while True:
        check()
        data = stream.read(1024*1024)
        if not data:
            return digest.hexdigest()
        digest.update(data)


def export_core(source_path, destination_path, check=lambda: None):
    """Require the exact reviewed checkpoint and create a new file only."""
    destination = Path(destination_path)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with open(source_path, "rb") as source:
        identity = os.fstat(source.fileno())
        if identity.st_size != CORE_BYTES or _fingerprint(source, check) != CORE_SHA256:
            raise ValueError("Unexpected source checkpoint fingerprint")
        source.seek(0)
        directory = read_directory(source, CORE_BYTES, check)
        fd, temporary = tempfile.mkstemp(prefix=".qwen4-mtp-", dir=destination.parent)
        try:
            with os.fdopen(fd, "w+b") as target:
                report = _export(source, target, directory, check)
                report["sha256"] = _fingerprint(target, check)
                report["core_sha256"] = CORE_SHA256
                os.fsync(target.fileno())
                final = os.fstat(source.fileno())
                if (identity.st_size, identity.st_mtime_ns, identity.st_ctime_ns) != (
                        final.st_size, final.st_mtime_ns, final.st_ctime_ns):
                    raise ValueError("Checkpoint changed during export")
            check()
            # Publish the finished file atomically without replacing any path.
            os.link(temporary, destination)
            return report
        finally:
            os.unlink(temporary)
