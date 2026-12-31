"""Gather packed token and PLE rows for the Intel GPU, without expanding the table."""
import math
import os
import struct

from benchmarks.native_runtime.intel_graph import CAPACITY
from speculative.qwen4_gguf_header import read_directory

TOKEN = "token_embd.weight"
TABLE = "per_layer_token_embd.weight"
SCALE = "per_layer_token_embd.scale"
MASK64 = (1 << 64) - 1


def _read(stream, offset, size):
    stream.seek(offset)
    raw = stream.read(size)
    if len(raw) != size:
        raise ValueError("Truncated token or PLE row")
    return raw


def _destination(dest, size):
    try:
        view = memoryview(dest)
    except TypeError as error:
        raise ValueError("Expected a writable byte buffer") from error
    if (view.readonly or not view.c_contiguous or view.ndim != 1 or
            view.itemsize != 1 or view.nbytes != size):
        raise ValueError("Invalid packed row destination")
    return view.cast("B")


def _read_into(stream, offset, dest):
    if os.preadv(stream.fileno(), [dest], offset) != dest.nbytes:
        raise ValueError("Truncated token or PLE row")


def _table(stream):
    size = stream.seek(0, 2)
    stream.seek(0)
    directory = read_directory(stream, size)
    # The bounded directory reader skips split metadata, but retains its spans.
    for name, value in (("split.no", 1), ("split.count", 2)):
        start, end = directory.metadata_spans.get(name, (0, 0))
        expected = struct.pack("<Q", len(name)) + name.encode() + struct.pack("<IH", 2, value)
        if end - start != len(expected) or _read(stream, start, len(expected)) != expected:
            raise ValueError("Invalid PLE split identity")
    if (directory.metadata.get("general.architecture", "qwen4exp") != "qwen4exp"
            or len(directory.tensors) != 1 or directory.tensors[0].name != TABLE
            or any(TABLE in directory.metadata.get("prism.hadamard." + key, [])
                   for key in ("weight_names", "inverse_weight_names"))):
        raise ValueError("Expected the isolated Qwen4 PLE shard")
    return directory


class Gather:
    """Use open, verified files. The caller owns both streams and the committed history."""

    def __init__(self, graph, core_stream, table_stream):
        self.core = core_stream
        self.table = table_stream
        self.vocab = graph.vocab
        directory = _table(table_stream)
        token = graph.tensors[TOKEN]
        table = directory.tensors[0]
        meta = graph.metadata

        def integer(name, lo, hi):
            value = meta.get("qwen4exp." + name)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"Invalid PLE field {name}")
            return value

        def heads(name, count):
            values = meta.get("qwen4exp.ple." + name)
            if (not isinstance(values, list) or len(values) != count
                    or any(type(v) is not int or not 0 <= v <= MASK64 for v in values)):
                raise ValueError(f"Invalid PLE array {name}")
            return tuple(values)

        width = integer("embedding_length_per_layer_input", 1, graph.width)
        self.order = integer("ple.ngram_size", 2, 8)
        self.per_order = integer("ple.heads_per_ngram", 1, 64)
        self.eos = integer("ple.eos_token_id", 0, self.vocab - 1)
        count = (self.order - 1) * self.per_order
        if (count > 64 or count * width != graph.width or token.kind != 66
                or token.shape != (graph.width, self.vocab) or table.kind != 8
                or len(table.shape) != 2 or table.shape[0] != width):
            raise ValueError("Expected U27_1 token and Q8_0 PLE geometry")
        self.multipliers = heads("layer_multipliers", self.order)
        self.offsets = heads("head_offsets", count)
        self.sizes = heads("head_vocab_sizes", count)
        limit = min(table.shape[1], (1 << 31) - 1)
        if any(n == 0 or start + n > limit for start, n in zip(self.offsets, self.sizes)):
            raise ValueError("Invalid PLE head range")
        self.token_offset = graph.data_base + token.offset
        self.token_stride = token.n_bytes // self.vocab
        self.ple_offset = directory.data_base + table.offset
        self.ple_stride = table.n_bytes // table.shape[1]
        self.scale = 1.0
        if SCALE in graph.tensors:
            scale = graph.tensors[SCALE]
            if (scale.kind != 0 or scale.n_bytes != 4
                    or SCALE in meta.get("prism.hadamard.weight_names", [])):
                raise ValueError("Expected an unrotated FP32 PLE scale")
            self.scale, = struct.unpack("<f", _read(self.core, graph.data_base + scale.offset, 4))
            if not math.isfinite(self.scale) or self.scale <= 0:
                raise ValueError("Invalid PLE scale")

    def _token_position(self, token):
        if type(token) is not int or not 0 <= token < self.vocab:
            raise ValueError("Invalid embedding token")
        return self.token_offset + token * self.token_stride

    def token_row(self, token):
        """Read one original token embedding without constructing PLE rows."""
        return _read(self.core, self._token_position(token), self.token_stride)

    def token_row_into(self, token, dest):
        """Fill the exact draft embedding buffer without moving the file cursor."""
        _read_into(self.core, self._token_position(token), _destination(dest, self.token_stride))

    def _positions(self, history_tokens):
        """Yield the token row followed by all PLE heads in age order."""
        if (not 1 <= len(history_tokens) <= CAPACITY
                or any(type(t) is not int or not 0 <= t < self.vocab for t in history_tokens)):
            raise ValueError("Invalid token history")
        token = history_tokens[-1]
        yield self.core, self._token_position(token), self.token_stride
        # Match the checkpoint's unsigned 64-bit products and EOS cutoff.
        key = (token * self.multipliers[0]) & MASK64
        cut = False
        for age in range(1, self.order):
            previous = self.eos if cut or age >= len(history_tokens) else history_tokens[-age - 1]
            cut = previous == self.eos
            key ^= (previous * self.multipliers[age]) & MASK64
            for h in range((age - 1) * self.per_order, age * self.per_order):
                row = self.offsets[h] + key % self.sizes[h]
                yield self.table, self.ple_offset + row * self.ple_stride, self.ple_stride

    def rows(self, history_tokens):
        """Pack U27_1 followed by all Q8_0 heads for the final token, in age order."""
        return b"".join(_read(*entry) for entry in self._positions(history_tokens))

    def rows_into(self, history_tokens, dest):
        """Fill a single shared GPU frame with positional reads, without staging."""
        size = self.token_stride + len(self.offsets) * self.ple_stride
        view = _destination(dest, size)
        cursor = 0
        for stream, offset, length in self._positions(history_tokens):
            _read_into(stream, offset, view[cursor:cursor+length])
            cursor += length
