"""Record single, paired and four-position Qwen4 command lists for Intel.

All offsets in the programs are FP32 element indices in one arena.
The low end holds persistent state and constants shared between recordings.
Scratch at the high end is recycled after each residual injection. Only
constant vectors and routing tables are read here, never the matrix payloads.
Every submission must commit its known first input. Up to three subsequent
draft positions can be rejected by advancing only the committed cursor.
"""
from array import array
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys

from speculative.qwen4_gguf_header import read_directory
from speculative.qwen4_shared_repack import repack

ARENA_FLOATS = 66 * 1024 * 1024
CAPACITY = 65
TILES = 256
BATCHES = (1, 2, 4)
(NORMALIZE, LOW_RANK, MIX, SCATTER, HADAMARD, ROUTE, SWIGLU, REDUCE,
 CONVOLVE, DELTA, GATE, ROTATE, ATTENTION, PLE_GATE, PLE_ADD, ARGMAX, MAT) = range(17)


@dataclass
class Graph:
    arena: array
    hidden: int
    lookup: int
    winners: int
    programs: list
    tensors: dict
    data_base: int
    metadata: dict
    vocab: int
    width: int
    lanes: int
    # Mutable model state in allocation order, including unused KV capacity.
    # The submission cursor and public input/output frames are transient.
    state_spans: tuple[tuple[int, int], ...]


def _bits(value):
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 < value <= 3.4028234663852886e38:
        raise ValueError("Expected a positive FP32 parameter")
    word, = struct.unpack("<I", struct.pack("<f", value))
    if not word:
        raise ValueError("Underflow in FP32 parameter")
    return word


def _groups(n):
    return (n + 127) // 128


def _power(value):
    return type(value) is int and 0 < value <= 65536 and not value & (value - 1)


def _basis(metadata):
    """Bind signed PRISM transforms by weight name, keeping explicit signs per width."""
    meta = {k.removeprefix("prism.hadamard."): v for k, v in metadata.items()
            if k.startswith("prism.hadamard.")}
    if not meta:
        return {}, {}, False
    if (meta.get("version") != 3 or meta.get("axis") != "input-last-dimension"
            or meta.get("transform") != "normalized-sylvester-walsh-hadamard"
            or meta.get("inverse_weight_names") or "inverse_block_sizes" in meta):
        raise ValueError("Unsupported PRISM basis")
    default = meta.get("block_size")
    names = meta.get("weight_names")
    if not _power(default) or not isinstance(names, list) or not names:
        raise ValueError("Invalid PRISM binding")
    sizes = meta.get("block_sizes", [0] * len(names))
    if not isinstance(sizes, list) or len(sizes) != len(names):
        raise ValueError("Incorrect PRISM block count")
    blocks = {}
    for name, size in zip(names, sizes):
        if (not isinstance(name, str) or not name or name in blocks or type(size) is not int
                or (size and not _power(size))):
            raise ValueError("Invalid PRISM block")
        blocks[name] = size or default
    signs = {}
    if meta.get("sign_mode") == "explicit":
        widths, values = meta.get("sign_widths"), meta.get("sign_values")
        if (not isinstance(widths, list) or not widths or not isinstance(values, list)
                or any(type(x) is not int or x not in (-1, 1) for x in values)):
            raise ValueError("Invalid PRISM signs")
        i = 0
        for width in widths:
            if type(width) is not int or width <= 0 or width in signs or i + width > len(values):
                raise ValueError("Invalid PRISM sign widths")
            signs[width] = values[i:i + width]
            i += width
        if i != len(values):
            raise ValueError("Unexpected PRISM sign data")
    elif meta.get("sign_mode") != "identity":
        raise ValueError("Unsupported PRISM sign mode")
    grouped = meta.get("gdn_v_grouped", False)
    if type(grouped) is not bool:
        raise ValueError("Invalid PRISM grouping")
    return blocks, signs, grouped


def _decode_vector(kind, raw):
    if kind == 0:
        values = array("f")
        values.frombytes(raw)
    elif kind == 1:
        values = array("f", (x for x, in struct.iter_unpack("<e", raw)))
    elif kind == 30:
        values = array("f", (struct.unpack("<f", b"\0\0" + x)[0]
                             for x, in struct.iter_unpack("<2s", raw)))
    elif kind in (8, 66, 68):
        q8 = raw if kind == 8 else repack(raw, kind)
        values = array("f", (scale * x for scale, *codes in struct.iter_unpack("<e32b", q8)
                             for x in codes))
    else:
        raise ValueError(f"Unsupported vector kind {kind}")
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite vector")
    return values


class _Recorder:
    def __init__(self, stream, directory, check):
        self.stream, self.directory, self.check = stream, directory, check
        self.tensors = {tensor.name: tensor for tensor in directory.tensors}
        meta = directory.metadata
        if meta.get("general.architecture") != "qwen4exp":
            raise ValueError("Expected qwen4exp")
        self.blocks, self.signs, self.grouped = _basis(meta)
        self._configure(meta)
        self.arena = array("f", [0, 0])  # Position and committed recurrent slot.
        self.persistent = {}
        self.state_spans = []
        self.top = self.scratch_floor = ARENA_FLOATS
        frames = max(BATCHES)
        self.hidden = self._reserve(self.size * frames)
        self.lookup = self._reserve(self.d * frames)
        self.winners = self._reserve(2 * TILES * frames)
        self._vocabulary()

    def _configure(self, metadata):
        m = {k.removeprefix("qwen4exp."): v for k, v in metadata.items() if k.startswith("qwen4exp.")}

        def dim(key, cap):
            value = m.get(key)
            if type(value) is not int or not 0 < value <= cap:
                raise ValueError(f"Unsupported Qwen4 dimension {key}")
            return value

        self.layers = dim("block_count", 41)
        dim("nextn_predict_layers", 1)
        self.d = dim("embedding_length", 2048)
        self.lanes = dim("hyper_connection.count", 4)
        self.size = self.d * self.lanes
        self.rank = dim("hyper_connection.low_rank", 4096)
        self.experts = dim("expert_count", 256)
        self.active = dim("expert_used_count", min(self.experts, 32))
        self.expert_width = dim("expert_feed_forward_length", 8192)
        self.shared = dim("expert_shared_feed_forward_length", 8192)
        self.heads = dim("attention.head_count", 64)
        self.kv = dim("attention.head_count_kv", self.heads)
        self.key = dim("attention.key_length", 256)
        self.eps = _bits(m.get("attention.layer_norm_rms_epsilon"))
        self.base = _bits(m.get("rope.freq_base"))
        self.taps = dim("ssm.conv_kernel", 64)
        self.state_width = dim("ssm.state_size", 256)
        self.groups = dim("ssm.group_count", 65536)
        self.ssm_heads = dim("ssm.time_step_rank", 16384)
        self.inner = dim("ssm.inner_size", 16384)
        self.order = dim("ple.ngram_size", 8)
        self.kernel = dim("ple.conv_kernel", 1024)
        self.recurrent = m.get("attention.recurrent_layers")
        ratios = m.get("attention.compress_ratios")
        ple = m.get("ple.layers")
        context = dim("context_length", 1 << 24)
        top_k = dim("attention.indexer.top_k", context)
        scale = m.get("expert_weights_scale", 1.0)
        if type(scale) is not float:
            raise ValueError("Expected FP32 expert scale")
        self.expert_scale = _bits(scale or 1.0)
        if (self.layers < 2 or self.lanes < 2 or self.d % 128 or top_k < CAPACITY
                or self.heads % self.kv or self.key < 64 or m.get("attention.value_length") != self.key
                or m.get("rope.dimension_count") != 64 or m.get("rope.dimension_sections") != [11, 11, 10, 0]
                or self.ssm_heads % self.groups or self.inner != self.ssm_heads * self.state_width
                or not isinstance(self.recurrent, list) or len(self.recurrent) != self.layers
                or any(type(r) is not bool for r in self.recurrent) or self.recurrent[-1]
                or not isinstance(ple, list) or len(ple) != 1 or type(ple[0]) is not int
                or not 0 <= ple[0] < self.layers - 1 or not self.recurrent[ple[0]] or self.order < 2):
            raise ValueError("Invalid Qwen4 text geometry")
        self.ple_layer = ple[0]
        if (not isinstance(ratios, list) or len(ratios) != self.layers or not ratios[-1]
                or any(type(r) is not int or r and (rec or not 2 <= r <= 64 or r != ratios[-1] or top_k % r)
                       for rec, r in zip(self.recurrent, ratios))):
            raise ValueError("Unsupported Qwen4 attention state")

    def _vocabulary(self):
        emb, hi, lo, perm = ("token_embd.weight", "output_hi.weight", "output_lo.weight", "output_inv_perm")
        token, upper, lower, inverse = (self.tensors[name] for name in (emb, hi, lo, perm))
        if ("output.weight" in self.tensors or any(n in self.blocks for n in (emb, hi, lo, perm))
                or (token.kind, upper.kind, lower.kind, inverse.kind) != (66, 68, 66, 26)
                or len(token.shape) != 2 or token.shape[0] != self.d or token.shape[1] > 1_000_000
                or len(upper.shape) != 2 or upper.shape[0] != self.d
                or lower.shape != (self.d, token.shape[1] - upper.shape[1])
                or inverse.shape != (token.shape[1],)):
            raise ValueError("Invalid split vocabulary")
        self.vocab, self.hi = token.shape[1], upper.shape[1]
        ids = array("i")
        ids.frombytes(self._raw(perm))
        seen = bytearray(self.vocab)
        for index in ids:
            if not 0 <= index < self.vocab or seen[index]:
                raise ValueError("Invalid output permutation")
            seen[index] = 1
        self.perm = self._constant(perm, ids)

    def _raw(self, name):
        tensor = self.tensors[name]
        if name in self.blocks or tensor.n_bytes > 1 << 25:
            raise ValueError(f"Invalid constant {name}")
        self.stream.seek(self.directory.data_base + tensor.offset)
        raw = self.stream.read(tensor.n_bytes)
        if len(raw) != tensor.n_bytes:
            raise ValueError(f"Truncated constant {name}")
        return raw

    def _reserve(self, n):
        offset = len(self.arena)
        # A later layer's state must also survive earlier layers' scratch.
        if n <= 0 or offset + n > self.scratch_floor:
            raise ValueError("Intel state exceeds arena")
        self.arena.extend(array("f", [0]) * n)
        return offset

    def _scratch(self, width, count=1):
        n = width * self.batch * count
        if n <= 0 or self.top - n < len(self.arena):
            raise ValueError("Intel scratch exceeds arena")
        self.top -= n
        self.scratch_floor = min(self.scratch_floor, self.top)
        return self.top

    def _persistent(self, name, n):
        if name not in self.persistent:
            self.persistent[name] = self._reserve(n), n
        offset, count = self.persistent[name]
        if count != n:
            raise ValueError(f"Conflicting persistent shape {name}")
        return offset

    def _state(self, name, n):
        new = name not in self.persistent
        offset = self._persistent(name, n)
        if new:
            self.state_spans.append((offset, n))
        return offset

    def _constant(self, name, values):
        new = name not in self.persistent
        offset = self._persistent(name, len(values))
        if new:
            self.arena[offset:offset + len(values)] = array("f", values)
        return offset

    def _vector(self, name, count):
        if name in self.persistent:
            return self._persistent(name, count)
        tensor = self.tensors[name]
        if math.prod(tensor.shape) != count:
            raise ValueError(f"Invalid vector shape {name}")
        return self._constant(name, _decode_vector(tensor.kind, self._raw(name)))

    def _op(self, op, x, y, *args):
        self.program.append((op, x, y, 1, list(args), None))

    def _project(self, name, x, y, width, rows, depth=1, selection=0, mapping=0, per_slot=False):
        tensor = self.tensors[name]
        shape = tensor.shape + (1,) * (3 - len(tensor.shape))
        if (shape != (width, rows, depth) or tensor.kind not in (0, 1, 8, 64, 66, 67, 68)
                or tensor.n_bytes > 0xffffffff):
            raise ValueError(f"Unsupported Intel projection {name}")
        stride = tensor.n_bytes // (rows * depth)
        saved = self.top
        if name in self.blocks:
            block = self.blocks[name]
            if block > 4096 or width % block or self.signs and width not in self.signs:
                raise ValueError(f"Invalid PRISM width for {name}")
            sign = self._constant(f"signs/{width}", self.signs[width]) if self.signs else 0
            group_v = self.grouped and name.endswith(".ssm_out.weight")
            heads, groups = (self.ssm_heads, self.groups) if group_v else (0, 0)
            count = self.active if per_slot else 1
            base = self._scratch(width, count)
            self._op(HADAMARD, width // block, self.batch * count, x, base, width, block, sign, heads, groups)
            x = base
        active = self.active if selection else 0
        args = [x, y, width, rows, self.batch, tensor.kind, stride, active, selection, mapping, int(per_slot)]
        self.program.append((MAT, rows, 1, max(1, active * self.batch), args, name))
        self.top = saved

    def _dense(self, stem, x, width, rows):
        y = self._scratch(rows)
        self._project(stem + ".weight", x, y, width, rows)
        return y

    def _mix(self, stem, head=False):
        rows = self.rank if head else self.rank + self.lanes
        flat = self._scratch(self.size)
        self._op(NORMALIZE, self.lanes, self.batch, self.hidden, flat, self._vector(stem + "norm.weight", self.size),
                 self.d, self.lanes, self.eps)
        down = self._dense(stem + ("down" if head else "down_inject"), flat, self.size, rows)
        low = self._scratch(self.rank)
        self._op(LOW_RANK, _groups(self.rank), self.batch, down, low, self.rank, rows, self.lanes)
        up = self._dense(stem + "up", low, self.rank, self.size)
        x = self._scratch(self.d)
        self._op(MIX, _groups(self.d), self.batch, flat, up, x, self.d, self.lanes)
        return x, down

    def _inject(self, result, down):
        self._op(SCATTER, _groups(self.size), self.batch, self.hidden, result, down, self.d, self.lanes, self.rank)
        self.top = ARENA_FLOATS

    def _ple(self, prefix):
        key = self._dense(prefix + "key", self.lookup, self.d, self.size)
        value = self._dense(prefix + "value", self.lookup, self.d, self.d)
        gated, rows = self._scratch(self.size), self._state("ple", CAPACITY * self.size)
        self._op(PLE_GATE, self.lanes, self.batch, key, self.hidden, value,
                 self._vector(prefix + "norm_key.weight", self.size),
                 self._vector(prefix + "norm_query.weight", self.size), gated, rows, self.d, self.lanes, self.eps,
                 self._vector(prefix + "norm_conv.weight", self.size))
        self._op(PLE_ADD, _groups(self.size), self.batch, self.hidden, gated, rows,
                 self._vector(prefix + "conv1d.weight", self.size * self.kernel), self.size, self.kernel, self.order)
        self.top = ARENA_FLOATS

    def _tiers(self, prefix, down):
        """Check the two ID maps form a bijection onto disjoint physical planes."""
        stack = prefix + ("down_exps" if down else "gate_exps")
        mapping = prefix + ("down_map_" if down else "gu_map_")
        high = stack + "_hi.weight" in self.tensors
        required = [mapping + suffix + ".weight" for suffix in ("lo", "hi")]
        if (any((name in self.tensors) != high for name in required)
                or not down and (prefix + "up_exps_hi.weight" in self.tensors) != high):
            raise ValueError("Incomplete expert tiers")
        if not high:
            return [(".weight", self.experts, range(self.experts))]

        tiers = []
        for suffix, name in zip((".weight", "_hi.weight"), required):
            shape = self.tensors[stack + suffix].shape
            tensor = self.tensors[name]
            if (len(shape) != 3 or shape[2] > self.experts or tensor.kind not in (0, 26)
                    or tensor.shape != (1, self.experts)):
                raise ValueError("Invalid expert tier geometry")
            depth = shape[2]
            ids = array("f" if tensor.kind == 0 else "i")
            ids.frombytes(self._raw(name))
            if (any(x != -1 and not 0 <= x < depth for x in ids)
                    or sorted(x for x in ids if x >= 0) != list(range(depth))):
                raise ValueError("Invalid expert map")
            tiers.append((suffix, depth, ids))
        if any((a == -1) == (b == -1) for a, b in zip(tiers[0][2], tiers[1][2])):
            raise ValueError("Ambiguous expert map")
        return tiers

    def _expert_mat(self, stem, x, width, rows, selection, tiers, down=False):
        y = self._scratch(rows, self.active)
        for suffix, depth, ids in tiers:
            name = stem + "_exps" + suffix
            self._project(name, x, y, width, rows, depth, selection, self._constant("map/" + name, ids), down)
        return y

    def _ffn(self, prefix, x):
        k, width, shared = self.active, self.expert_width, self.shared
        logits = self._dense(prefix + "gate_inp", x, self.d, self.experts)
        selection, mass = self._scratch(k), self._scratch(k)
        self._op(ROUTE, 1, self.batch, logits, selection, mass, self.experts, k, self.expert_scale)
        gu, down = self._tiers(prefix, False), self._tiers(prefix, True)
        active = self._scratch(width, k)
        if prefix + "gate_up_exps.weight" in self.tensors:
            if any(prefix + n + ".weight" in self.tensors for n in ("gate_exps", "up_exps", "gate_exps_hi")):
                raise ValueError("Ambiguous expert projections")
            gate = self._expert_mat(prefix + "gate_up", x, self.d, 2 * width, selection, gu)
            up, stride = gate + width, 2 * width
        else:
            gate = self._expert_mat(prefix + "gate", x, self.d, width, selection, gu)
            up = self._expert_mat(prefix + "up", x, self.d, width, selection, gu)
            stride = width
        self._op(SWIGLU, _groups(width), self.batch * k, gate, up, active, width, stride)
        routed = self._expert_mat(prefix + "down", active, width, self.d, selection, down, True)
        gate = self._dense(prefix + "gate_shexp", x, self.d, shared)
        up = self._dense(prefix + "up_shexp", x, self.d, shared)
        common = self._scratch(shared)
        self._op(SWIGLU, _groups(shared), self.batch, gate, up, common, shared, shared)
        y = self._dense(prefix + "down_shexp", common, shared, self.d)
        score = self._dense(prefix + "gate_inp_shexp", x, self.d, 1)
        result = self._scratch(self.d)
        self._op(REDUCE, _groups(self.d), self.batch, routed, mass, y, score, result, self.d, k)
        return result

    def _recurrent(self, prefix, x):
        width, groups, heads = self.state_width, self.groups, self.ssm_heads
        inner, taps = self.inner, self.taps
        channels = 2 * groups * width + inner
        combined = prefix + "attn_qkv_gate.weight" in self.tensors
        stride = channels + (inner if combined else 0)
        qkv = self._dense(prefix + ("attn_qkv_gate" if combined else "attn_qkv"), x, self.d, stride)
        z = qkv + channels if combined else self._dense(prefix + "attn_gate", x, self.d, inner)
        fused = prefix + "ssm_beta_alpha.weight" in self.tensors
        ba = 2 * heads if fused else heads
        beta = self._dense(prefix + ("ssm_beta_alpha" if fused else "ssm_beta"), x, self.d, ba)
        alpha = beta + heads if fused else self._dense(prefix + "ssm_alpha", x, self.d, heads)
        conv, raw, result = self._scratch(channels), self._scratch(inner), self._scratch(inner)
        coeff = self._vector(prefix + "ssm_conv1d.weight", taps * channels)
        # The next convolution needs taps-1 committed rows even when the
        # previous block left three rejected rows in the circular buffer.
        ring = self._state(prefix + "history", (taps + 2) * channels)
        self._op(CONVOLVE, 2 * groups + heads, 1, qkv, stride, coeff, ring, conv,
                 width, groups, heads, taps, self.batch, self.eps)
        rates = self._vector(prefix + "ssm_a", heads)
        if any(v > 0 for v in self.arena[rates:rates + heads]):
            raise ValueError("Invalid recurrent decay rate")
        self._op(DELTA, inner, 1, conv, beta, alpha, ba, self._vector(prefix + "ssm_dt.bias", heads), rates,
                 self._state(prefix + "memory", 4 * inner * width), raw, width, groups, heads, self.batch)
        self._op(GATE, heads, self.batch, raw, z, stride if combined else inner,
                 self._vector(prefix + "ssm_norm.weight", width), result, width, heads, self.eps)
        return self._dense(prefix + "ssm_out", result, inner, self.d)

    def _attention(self, prefix, x):
        width, heads, groups = self.key, self.heads, self.kv
        qsize, kvsize = heads * width, groups * width
        q = self._dense(prefix + "attn_q", x, self.d, 2 * qsize)
        k = self._dense(prefix + "attn_k", x, self.d, kvsize)
        v = self._dense(prefix + "attn_v", x, self.d, kvsize)
        keys = self._state(prefix + "keys", CAPACITY * kvsize)
        values = self._state(prefix + "values", CAPACITY * kvsize)
        rot, result = self._scratch(qsize), self._scratch(qsize)
        self._op(ROTATE, heads + groups, self.batch, q, k, v,
                 self._vector(prefix + "attn_q_norm.weight", width),
                 self._vector(prefix + "attn_k_norm.weight", width), rot, keys, values,
                 width, heads, groups, 64, self.base, self.eps)
        self._op(ATTENTION, heads, self.batch, rot, q, keys, values, result, width, heads, groups)
        return self._dense(prefix + "attn_output", result, qsize, self.d)

    def _record(self, batch):
        self.program = []
        self.batch = batch
        for i in range(self.layers - 1):
            self.check()
            prefix = f"blk.{i}."
            if i == self.ple_layer:
                self._ple(prefix + "ple_")
            x, down = self._mix(prefix + "hc_attn_")
            step = self._recurrent if self.recurrent[i] else self._attention
            self._inject(step(prefix, x), down)
            x, down = self._mix(prefix + "hc_ffn_")
            self._inject(self._ffn(prefix + "ffn_", x), down)
        x, _ = self._mix("output_hc_", head=True)
        upper = self._dense("output_hi", x, self.d, self.hi)
        lower = self._dense("output_lo", x, self.d, self.vocab - self.hi)
        self._op(ARGMAX, TILES, batch, upper, lower, self.perm, self.winners, self.vocab, self.hi)
        self.top = ARENA_FLOATS
        return self.program

    def build(self):
        # Record the largest scratch requirement first, while allocating state.
        programs = [self._record(batch) for batch in reversed(BATCHES)]
        programs.reverse()
        return Graph(self.arena, self.hidden, self.lookup, self.winners, programs,
                     self.tensors, self.directory.data_base, self.directory.metadata,
                     self.vocab, self.d, self.lanes, tuple(self.state_spans))


def build(core_path, check=lambda: None):
    """Record all programs for an already verified, immutable core GGUF."""
    if sys.byteorder != "little" or array("f").itemsize != 4 or array("i").itemsize != 4:
        raise ValueError("Expected little-endian FP32 and INT32")
    with Path(core_path).open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(0)
        directory = read_directory(stream, size, check)
        try:
            return _Recorder(stream, directory, check).build()
        except KeyError as exc:
            raise ValueError(f"Missing Qwen4 tensor or field {exc}") from exc
