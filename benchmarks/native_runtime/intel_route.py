"""Fuse compatible routed gate/up projections in a recorded Intel program."""
import re

from benchmarks.native_runtime.intel_graph import ARENA_FLOATS, BATCHES, HADAMARD, MAT, ROUTE, SWIGLU
from speculative.qwen4_gguf_header import TYPES


FUSED_GU = 89
_SUFFIXES = ("gate_exps.weight", "gate_exps_hi.weight", "up_exps.weight", "up_exps_hi.weight")


def _command(op, code, count):
    return (op[0] == code and len(op[4]) == count
            and (isinstance(op[5], str) if code == MAT else op[5] is None)
            and all(type(x) is int and 0 <= x <= 0xffffffff for x in (*op[1:4], *op[4])))


def _tiers(arena, maps, experts, depths):
    """Gate and up tables have separate addresses. Compare their contents."""
    if any(at < 2 or at + experts > len(arena) for at in maps):
        return False
    low, high, up_low, up_high = (arena[at:at + experts] for at in maps)
    if low != up_low or high != up_high:
        return False
    # Every slot must select exactly one physical plane, with each plane
    # reachable once. In particular, a shared invalid map cannot be fused.
    if any((lo == -1) == (hi == -1) for lo, hi in zip(low, high)):
        return False
    return all(sorted(x for x in ids if x != -1) == list(range(depth))
               for ids, depth in zip((low, high), depths))


def _scratch(arena, regions):
    """All live ranges are half-open intervals above persistent storage."""
    end = len(arena)
    for start, count in sorted(regions):
        if start < end:
            return False
        end = start + count
    return end <= ARENA_FLOATS


def _inputs(arena, transforms, inputs, live, width, batch):
    if not transforms:
        return (len(set(inputs)) == 1
                and _scratch(arena, [*live, (inputs[0], width * batch)]))

    source, _, _, block, signs, _, _ = transforms[-1][4]
    if not 0 < block <= 4096 or block & (block - 1) or width % block:
        return False
    if signs and (signs < 2 or signs + width > len(arena)
                  or any(v not in (-1, 1) for v in arena[signs:signs + width])):
        return False
    for i, (op, x) in enumerate(zip(transforms, inputs)):
        src, dst, size, tile, at, heads, groups = op[4]
        if (op[1:4] != (width // block, batch, 1)
                or (src, dst, size, tile, heads, groups) != (source, x, width, block, 0, 0)):
            return False
        if at != signs and (not signs or at < 2 or at + width > len(arena)
                            or arena[at:at + width] != arena[signs:signs + width]):
            return False
        # Gate scratch is recycled for the up output. Only the last
        # transform survives, so its destination must be safe for both.
        regions = live[:-1] if i < 2 else live
        if not _scratch(arena, [*regions, (src, width * batch), (dst, width * batch)]):
            return False
    return True


def _fuse(graph, batch, route, transforms, mats, activation):
    if (not _command(route, ROUTE, 6) or route[1:4] != (1, batch, 1)
            or not _command(activation, SWIGLU, 5)
            or not all(_command(op, MAT, 11) for op in mats)
            or not all(_command(op, HADAMARD, 7) for op in transforms)):
        return None

    names = tuple(op[5] for op in mats)
    prefix = names[0].removesuffix(_SUFFIXES[0])
    if (not re.fullmatch(r"blk\.\d+\.ffn_", prefix)
            or names != tuple(prefix + suffix for suffix in _SUFFIXES)):
        return None
    logits, selection, mass, experts, active, _ = route[4]
    gate, up, output, rows, stride = activation[4]
    width = graph.width
    slots = active * batch
    if (not 0 < active <= experts <= 256 or not 0 < width <= 2048 or width % 512
            or not 0 < rows <= 32768 or stride != rows
            or activation[1:4] != ((rows + 127) // 128, slots, 1)):
        return None

    depths = []
    for op, kind, dest in zip(mats, (67, 64, 67, 64), (gate, gate, up, up)):
        tensor = graph.tensors.get(op[5])
        if (tensor is None or tensor.kind != kind or len(tensor.shape) != 3
                or tensor.shape[:2] != (width, rows) or not 0 < tensor.shape[2] < experts):
            return None
        depths.append(tensor.shape[2])
        _, block, size = TYPES[kind]
        raw_stride = width // block * size
        p = op[4]
        if (op[1:4] != (rows, 1, slots) or tensor.n_bytes != raw_stride * rows * depths[-1]
                or p[1:9] != [dest, width, rows, batch, kind, raw_stride, active, selection]
                or p[10] != 0):
            return None
    if (depths[:2] != depths[2:] or sum(depths[:2]) != experts
            or not _tiers(graph.arena, [op[4][9] for op in mats], experts, depths[:2])):
        return None

    live = [(logits, experts * batch), (selection, slots), (mass, slots),
            (output, rows * slots), (gate, rows * slots), (up, rows * slots)]
    inputs = [op[4][0] for op in mats]
    if not _inputs(graph.arena, transforms, inputs, live, width, batch):
        return None

    low, high = mats[0][4], mats[1][4]
    # Keep the original low tier ABI through the per-slot flag at p[10].
    # The host installs packed strides and the three extra weight IDs.
    args = [inputs[-1], *low[1:], depths[0], experts, high[9], high[6], depths[1], up]
    return FUSED_GU, rows, 1, slots, args, names


def optimize(graph, batch):
    """Return a separate command list. Unmatched layers keep the control path."""
    if type(batch) is not int or batch not in BATCHES:
        raise ValueError("Expected a single, paired or four-position Intel program")
    program = graph.programs[BATCHES.index(batch)]
    result = []
    stats = dict(fused_layers=0, skipped_groups=0, removed_hadamards=0, removed_dispatches=0)
    i = 0
    while i < len(program):
        op = program[i]
        result.append(op)
        i += 1
        if op[0] != ROUTE or i == len(program):
            continue
        step = 2 if program[i][0] == HADAMARD else 1
        end = i + 4 * step
        if end >= len(program):
            continue
        transforms = program[i:end:2] if step == 2 else []
        mats = program[i + step - 1:end:step]
        fused = _fuse(graph, batch, op, transforms, mats, program[end])
        if fused is None:
            continue
        if transforms:
            result.append(transforms[-1])
            stats["removed_hadamards"] += len(transforms) - 1
        result.append(fused)
        stats["fused_layers"] += 1
        stats["skipped_groups"] += 2 * fused[1] * fused[3]
        i = end
    stats["removed_dispatches"] = len(program) - len(result)
    return result, stats
