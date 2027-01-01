"""Insert per-layer expert grouping and verify four-position replay evidence."""
from benchmarks.native_runtime import intel_factor, intel_graph as g
from benchmarks.native_runtime.intel_route import FUSED_GU

GROUP = 93
BLOCKS, LAYERS, SLOTS, EXPERTS = 16, 40, 32, 256
WORDS = LAYERS * 2 * SLOTS

# pack.h stores 33 bytes per 128 T3_2 columns and 50 per P5_1 group.
# Rows at these widths need no additional dword padding.
_GATE_UP = {67: 2 * 512 * 16 * 33, 64: 2 * 512 * 16 * 50}
_DOWN = 2048 * 4 * 50


def _uint(n):
    return type(n) is int and 0 <= n <= 0xffffffff


def _disjoint(*spans):
    end = 2
    for start, length in sorted(spans):
        if start < end or start + length > g.ARENA_FLOATS:
            raise ValueError("Invalid or overlapping routed buffers")
        end = start + length


def _transform(ops, src, dst, width, rows):
    if not ops:
        if src != dst:
            raise ValueError("Missing routed input producer")
        return
    op, x, y, z, p, name = ops[0]
    if (len(ops) != 1 or op != g.HADAMARD or name is not None or len(p) != 7 or
            p[:3] != [src, dst, width] or p[5:] != [0, 0] or
            x * p[3] != width or (y, z) != (rows, 1) or p[3] & (p[3] - 1)):
        raise ValueError("Unexpected routed input transform")
    _disjoint((src, rows * width), (dst, rows * width))


def _routes(ops, batch=4):
    """Check selector, gate/up, activation, down and reduction dependencies."""
    if type(batch) is not int or batch not in (2, 3, 4):
        raise ValueError("Expert reuse requires two to four positions")
    slots = 8 * batch
    routes, fused, downs, reductions = [], [], [], []
    for i, (op, x, y, z, p, name) in enumerate(ops):
        if (not isinstance(p, list) or not all(_uint(n) for n in (op, x, y, z, *p))
                or not min(x, y, z) or (op > g.MAT and op != FUSED_GU)):
            raise ValueError("Invalid expert reuse command")
        if op == g.ROUTE:
            routes.append(i)
        elif op == FUSED_GU:
            fused.append(i)
        elif op == g.REDUCE:
            reductions.append(i)
        elif op == g.MAT:
            if len(p) != 11 or p[4] != batch or not isinstance(name, str):
                raise ValueError("Invalid expert reuse projection")
            if p[7] or name.endswith(".ffn_down_exps.weight"):
                downs.append(i)
    if any(len(indices) != LAYERS for indices in (routes, fused, downs, reductions)):
        raise ValueError("Expected forty complete expert layers")

    for layer, (i, j, k, end) in enumerate(zip(routes, fused, downs, reductions, strict=True)):
        prefix = f"blk.{layer}.ffn_"
        names = tuple(prefix + part + ".weight" for part in
                      ("gate_exps", "gate_exps_hi", "up_exps", "up_exps_hi"))
        limit = routes[layer+1] if layer+1 < LAYERS else len(ops)
        if not (0 < i < j and j + 1 < k < end < limit):
            raise ValueError("Unexpected expert execution order")
        router, route, gu, act, down, reduce = (ops[n] for n in (i-1, i, j, j+1, k, end))
        r, q, f, a, d, out = (cmd[4] for cmd in (router, route, gu, act, down, reduce))
        if (route[1:4] != (1, batch, 1) or route[5] is not None or len(q) != 6 or q[3:5] != [256, 8]
                or router[:4] != (g.MAT, 256, 1, 1) or router[5] != prefix + "gate_inp.weight"
                or r[1:5] != [q[0], 2048, 256, batch] or (r[5], r[6]) not in ((1, 4096), (0, 8192))
                or any(r[7:])):
            raise ValueError("Invalid router projection or selection")
        selector, mass = q[1:3]
        if (gu[1:4] != (512, 1, slots) or gu[5] != names or len(f) != 17
                or f[2:9] != [2048, 512, batch, 67, 432, 8, selector] or f[10] != 0
                or not 0 < f[11] < EXPERTS or f[12] != EXPERTS or f[14:16] != [640, EXPERTS-f[11]]
                or act[:4] != (g.SWIGLU, 4, slots, 1) or act[5] is not None or len(a) != 5
                or a[:2] != [f[1], f[16]] or a[3:] != [512, 512]):
            raise ValueError("Invalid fused expert or activation")
        if (down[1:4] != (2048, 1, slots) or down[5] != prefix + "down_exps.weight"
                or d[2:9] != [512, 2048, batch, 64, 160, 8, selector] or d[10] != 1
                or reduce[1:4] != (16, batch, 1) or reduce[5] is not None or len(out) != 7
                or out[:2] != [d[1], mass] or out[5:] != [2048, 8]):
            raise ValueError("Invalid routed down projection or reduction")

        source = r[0]
        if i >= 2 and ops[i-2][0] == g.HADAMARD:
            if not ops[i-2][4]:
                raise ValueError("Missing router input transform")
            source = ops[i-2][4][0]
            _transform(ops[i-2:i-1], source, r[0], 2048, batch)
        _transform(ops[i+1:j], source, f[0], 2048, batch)
        _transform(ops[j+2:k], a[2], d[0], 512, slots)
        # Projection scratch may be reused by a subsequent projection.
        live = ((selector, slots), (mass, slots), (f[9], EXPERTS), (f[13], EXPERTS), (d[9], EXPERTS))
        _disjoint(*live, (q[0], batch*256), (source, batch*2048))
        _disjoint(*live, (f[0], batch*2048), (f[1], slots*512), (f[16], slots*512), (a[2], slots*512))
        _disjoint(*live, (d[0], slots*512), (d[1], slots*2048))
        yield i, f


def grouped(ops, batch=4):
    """Return an independent recording with one grouping pass per layer."""
    inserts = {i: (GROUP, 1, 1, 1, [f[8], layer, 8*batch], None)
               for layer, (i, f) in enumerate(_routes(ops, batch))}
    result = []
    for i, (op, x, y, z, p, name) in enumerate(ops):
        result.append((op, x, y, z, p.copy(), name))
        if i in inserts:
            result.append(inserts[i])
    return result


def labels(ops, batch=4):
    """Include the two I/O launches and all forty new grouping launches."""
    original = [cmd for cmd in ops if cmd[0] != GROUP]
    if (any(not all(_uint(n) for n in (*cmd[:4], *cmd[4])) for cmd in ops if cmd[0] == GROUP)
            or grouped(original, batch) != ops):
        raise ValueError("Misplaced or invalid grouping dispatch")
    result = intel_factor.labels(original, batch=batch)
    for i, cmd in enumerate(ops):
        if cmd[0] == GROUP:
            result.insert(i + 1, "expert_groups")
    return result


def tiers(graph, ops):
    """Read both physical maps in logical expert order, without inferring IDs."""
    result = []
    for _, f in _routes(ops):
        low, high = (graph.arena[at:at+EXPERTS] for at in (f[9], f[13]))
        for ids, depth in ((low, f[11]), (high, f[15])):
            if len(ids) != EXPERTS or sorted(x for x in ids if x != -1) != list(range(depth)):
                raise ValueError("Invalid expert plane map")
        if any((lo == -1) == (hi == -1) for lo, hi in zip(low, high)):
            raise ValueError("Ambiguous expert tier")
        result.append([67 if x != -1 else 64 for x in low])
    return result


def _traffic(before, after):
    return dict(without_reuse=before, with_reuse=after, saved=before-after)


def summarize(blocks, tiers, *, batch=4, block_count=BLOCKS):
    """Count distinct experts per layer per block, never across layer boundaries."""
    if (type(tiers) is not list or len(tiers) != LAYERS or
            any(type(row) is not list or len(row) != EXPERTS or
                any(type(kind) is not int or kind not in _GATE_UP for kind in row) for row in tiers)):
        raise ValueError("Invalid expert tiers")
    if (type(batch) is not int or batch not in (3, 4) or not _uint(block_count) or
            not block_count or type(blocks) is not list or len(blocks) != block_count):
        raise ValueError("Invalid expert replay geometry")
    slots_per_layer = 8*batch
    fanout = {str(i): 0 for i in range(1, batch+1)}
    gu_before = gu_after = 0
    for block in blocks:
        if type(block) is not list or len(block) != 2*LAYERS*slots_per_layer or not all(map(_uint, block)):
            raise ValueError("Invalid expert replay block")
        for layer, kinds in enumerate(tiers):
            at = layer * 2 * slots_per_layer
            ids = block[at:at+slots_per_layer]
            if (max(ids) >= EXPERTS or
                    any(len(set(ids[t:t+8])) != 8 for t in range(0, slots_per_layer, 8))):
                raise ValueError("Invalid token expert selection")
            groups = {}
            for slot, expert in enumerate(ids):
                groups.setdefault(expert, []).append(slot)
            expected = [0] * slots_per_layer
            for expert, slots in groups.items():
                expected[slots[0]] = int.from_bytes(bytes(i+1 for i in slots), "little")
                fanout[str(len(slots))] += 1
                size = _GATE_UP[kinds[expert]]
                gu_before += size * len(slots)
                gu_after += size
            if block[at+slots_per_layer:at+2*slots_per_layer] != expected:
                raise ValueError("Incorrect expert group descriptors")
    assignments = block_count * LAYERS * slots_per_layer
    unique = sum(fanout.values())
    down_before, down_after = assignments * _DOWN, unique * _DOWN
    return dict(assignments=assignments, unique=unique, collapsed_slots=assignments-unique,
                fanout=fanout, logical_packed_bytes=dict(
                    gate_up=_traffic(gu_before, gu_after),
                    down=_traffic(down_before, down_after),
                    total=_traffic(gu_before+down_before, gu_after+down_after)))


def active_weights(blocks, tiers, count, resident_bytes, *, batch=3):
    """Account for one logical read per selected packed row, before caches."""
    routing = summarize(blocks, tiers, batch=batch, block_count=count)
    experts = sum(_GATE_UP[kind] + _DOWN for layer in tiers for kind in layer)
    if type(resident_bytes) is not int or resident_bytes <= experts:
        raise ValueError("Invalid target matrix footprint")
    dense = resident_bytes-experts
    selected = routing["logical_packed_bytes"]["total"]["with_reuse"]
    return dict(dense_bytes_per_block=dense, blocks=count, routes=routing,
                mean_matrix_bytes_per_block=dense+selected/count)
