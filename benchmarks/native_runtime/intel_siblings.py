"""Share identical input transforms across adjacent B3 dense projections."""
from benchmarks.native_runtime import intel_graph as g


# At most 40 shared MLP pairs, 30 recurrent pairs, 10 attention
# triplets and one PLE pair in the pinned decoder.
MAX_SAVED = 40 + 30 + 2*10 + 1
_WIDTH, _BATCH = 2048, 3
_INPUT = _BATCH * _WIDTH
_STRIDE = _WIDTH // 128 * 80  # Raw GGUF U27_1, before native packing.
_LAYERS = {f"blk.{i}" for i in range(40)}
_QKV = (("attn_q", 8192), ("attn_k", 512), ("attn_v", 512))
_GROUPS = (
    (("ffn_gate_shexp", 512), ("ffn_up_shexp", 512)),
    (("attn_qkv_gate", 12288), ("ssm_beta_alpha", 64)),
    (("ple_key", 8192), ("ple_value", 2048)),
    _QKV, _QKV[:2], _QKV[1:],
)


def _matches(ops, layer, group):
    if len(ops) != 2 * len(group):
        return False
    if any(type(v) is not int or not 0 <= v <= 0xffffffff
           for cmd in ops for v in (*cmd[:4], *cmd[4])):
        return False
    if len(ops[0][4]) != 7 or len(ops[1][4]) != 11:
        return False
    source, _, _, block, signs, _, _ = ops[0][4]
    if not 0 < block <= _WIDTH or block & (block - 1):
        return False

    # _dense allocates contiguous outputs downwards. Each temporary
    # transform is immediately below its output and is then released.
    high = ops[1][4][1] + _BATCH * group[0][1]
    output = high
    for (stem, rows), h, m in zip(group, ops[::2], ops[1::2], strict=True):
        output -= _BATCH * rows
        scratch = output - _INPUT
        if (h != (g.HADAMARD, _WIDTH // block, _BATCH, 1,
                  [source, scratch, _WIDTH, block, signs, 0, 0], None)
                or m != (g.MAT, rows, 1, 1,
                         [scratch, output, _WIDTH, rows, _BATCH, 66, _STRIDE, 0, 0, 0, 0],
                         f"{layer}.{stem}.weight")):
            return False

    # The final transform and outputs completely overwrite every previous
    # temporary. Neither source nor signs may intersect that entire region.
    spans = [(source, source + _INPUT), (output - _INPUT, high)]
    if signs:
        spans.append((signs, signs + _WIDTH))
    end = 2
    for start, stop in sorted(spans):
        if start < end or stop > g.ARENA_FLOATS:
            return False
        end = stop
    return True


def _window(ops, i):
    if ops[i][0] != g.HADAMARD or i + 3 >= len(ops):
        return None
    name = ops[i + 1][5]
    parts = name.rsplit(".", 2) if isinstance(name, str) else []
    if len(parts) != 3 or parts[0] not in _LAYERS:
        return None
    for group in _GROUPS:
        if group[0][0] == parts[1]:
            window = ops[i:i + 2 * len(group)]
            if _matches(window, parts[0], group):
                return window
    return None


def share(ops):
    """Return an independent recording, keeping unmatched commands unchanged."""
    commands = [(op, x, y, z, p[:], name) for op, x, y, z, p, name in ops]
    result = []
    i = 0
    while i < len(commands):
        window = _window(commands, i)
        if not window:
            result.append(commands[i])
            i += 1
            continue
        h = window[-2]
        result.append(h)
        for m in window[1::2]:
            m[4][0] = h[4][1]
            result.append(m)
        i += len(window)
    return result


def validate(original, reduced):
    """Only the number of Hadamard dispatches may change."""
    def projections(labels):
        return [label for label in labels if label != "hadamard"]

    if not 0 <= len(original)-len(reduced) <= MAX_SAVED or projections(original) != projections(reduced):
        raise ValueError("Invalid shared transform schedule")
