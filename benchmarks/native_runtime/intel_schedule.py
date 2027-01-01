"""Select single-token projection kernels and classify the separate replay."""
from benchmarks.native_runtime import intel_graph as g
from benchmarks.native_runtime.intel_route import FUSED_GU

ORDER = ("control", "optimized", "optimized", "control") * 2
HALF_ORDER = ("optimized", "half", "half", "optimized")
TRACE_STEPS = 8
(BASELINE, PAIRED, TUNED, HALF_INPUT, KV16, RESTORE_SHARED, RESTORE_MIXER, RESTORE_BOTH,
 TRACE_BASELINE, TRACE_TUNED, TRACE_KV16, TRACE_SHARED, TRACE_MIXER, TRACE_BOTH,
 ORACLE4, TRACE_ORACLE4, REUSE_DOWN, REUSE_GU, REUSE_BOTH,
 TRACE_DOWN, TRACE_GU, TRACE_REUSE, REUSE_TRIPLE, REUSE_PAIR,
 TRIPLE_BASE, TRIPLE_DOWN2, TRIPLE_SIGNED, TRIPLE_BOTH,
 TRACE_BASE3, TRACE_DOWN2, TRACE_SIGNED, TRACE_TRIPLE_BOTH, QUAD_DELTA, QUAD_BOTH,
 TRACE_QUAD_BOTH, TRACE_QUAD_DELTA,
 TRIPLE_GU2, TRIPLE_BLOCK, TRIPLE_EXPERTS2, TRIPLE_FUSED3,
 TRACE_GU2, TRACE_BLOCK, TRACE_EXPERTS2, TRACE_FUSED3, TRIPLE_SIBLINGS, TRACE_SIBLINGS,
 TRIPLE_FIXED, TRACE_FIXED, TRIPLE_DOWN4, TRACE_DOWN4,
 TRIPLE_SELECTIVE, TRACE_SELECTIVE, TRIPLE_SELECTIVE4, TRACE_SELECTIVE4,
 TRIPLE_QKV_PLANES, TRACE_QKV_PLANES, TRIPLE_QKV_TILE, TRACE_QKV_TILE,
 TRIPLE_GU2_BLOCK, TRACE_GU2_BLOCK, TRIPLE_QKV_DELTA, TRACE_QKV_DELTA,
 TRIPLE_QKV_READS, TRACE_QKV_READS, TRIPLE_MIXER_READS, TRACE_MIXER_READS,
 TRIPLE_DELTA_MIXER, TRACE_DELTA_MIXER) = range(68)
VERIFY_LISTS = {"serial": (KV16, TRACE_KV16), "quad": (ORACLE4, TRACE_ORACLE4),
                "down": (REUSE_DOWN, TRACE_DOWN), "gate_up": (REUSE_GU, TRACE_GU),
                "both": (REUSE_BOTH, TRACE_REUSE)}
FACTORS = {"current": (KV16, TRACE_KV16), "shared": (RESTORE_SHARED, TRACE_SHARED),
           "mixer": (RESTORE_MIXER, TRACE_MIXER), "both": (RESTORE_BOTH, TRACE_BOTH)}
DENSE66, WIDE66 = 90, 91


def specialize(ops, half=False):
    """Retain every dispatch and specialize only fixed, unrouted U27_1 products."""
    result = []
    stats = dict(dense66=0, wide66=0, fp16_inputs=0)
    for op, x, y, z, p, name in ops:
        if (op == g.MAT and len(p) == 11 and p[4:6] == [1, 66] and not any(p[7:]) and
                p[2] in (256, 512, 2048, 4096, 8192) and (x, y, z) == (p[3], 1, 1) and
                (name.startswith("output_hc_") or any(key in name for key in
                 (".hc_", ".attn_", ".ssm_", "_shexp.")))):
            wide = p[2] in (2048, 8192) and p[3] <= 512
            op = WIDE66 if wide else DENSE66
            stats["wide66" if wide else "dense66"] += 1
            # _project places private PRISM scratch immediately below its
            # output and releases it after this one matrix consumes it.
            use_half = False
            if half and result and result[-1][0] == g.HADAMARD:
                prev, gx, gy, gz, params, weight = result[-1]
                if (gy == gz == 1 and len(params) == 7 and params[1:3] == [p[0], p[2]] and
                        params[3]*gx == p[2] and p[0]+p[2] == p[1]):
                    result[-1] = (prev, gx, gy, gz, [*params, 1], weight)
                    use_half = True
                    stats["fp16_inputs"] += 1
            p = [*p, 0, 0, int(use_half)]
        result.append((op, x, y, z, p, name))
    return result, stats


def compact_kv(ops, batch=1):
    """Pack K and V into the first half of each consecutive FP32 cache pair."""
    if type(batch) is not int or batch not in g.BATCHES:
        raise ValueError("Unexpected KV batch size")
    result = []
    pairs = 0
    elements = g.CAPACITY * 2 * 256
    for op, x, y, z, p, name in ops:
        if op == g.ROTATE:
            if (len(p) != 14 or p[8:11] != [256, 16, 2] or p[7] != p[6]+elements or
                    (x, y, z) != (18, batch, 1)):
                raise ValueError("Unexpected KV append geometry")
            p = [*p[:7], p[6]+elements//2, *p[8:], 1]
        elif op == g.ATTENTION:
            if (not result or result[-1][0] != g.ROTATE or len(p) != 8 or
                    p[5:] != [256, 16, 2] or (x, y, z) != (16, batch, 1) or
                    p[2] != result[-1][4][6] or p[3] != p[2]+elements):
                raise ValueError("Mismatched KV consumer")
            p = [*p[:3], p[2]+elements//2, *p[4:], 1]
            pairs += 1
        result.append((op, x, y, z, p, name))
    if pairs != 10 or sum(op == g.ROTATE for op, *_ in result) != pairs:
        raise ValueError("Expected ten attention layers")
    return result


def stages(ops):
    """Label contiguous gate/up work including all input transforms."""
    result = ["embedding"]
    projecting = False
    for op, _, _, _, params, name in ops:
        if op == g.SWIGLU:
            projecting = False
        if projecting:
            stage = "expert_gate_up"
        elif op == g.ROUTE:
            stage = "router"
            projecting = True
        elif op in (g.MAT, DENSE66, WIDE66):
            if params[7]:
                stage = "expert_down"
            elif name in ("output_hi.weight", "output_lo.weight"):
                stage = "vocabulary"
            elif "_shexp." in name:
                stage = "shared_expert"
            elif ".hc_" in name or name.startswith("output_hc_"):
                stage = "channel_mixer_down" if "_down" in name else "channel_mixer_up"
            elif name.endswith(".ffn_gate_inp.weight"):
                stage = "router"
            elif ".ple_" in name:
                stage = "ple_projection"
            elif ".attn_qkv_gate." in name:
                stage = "ssm_qkv"
            elif ".ssm_beta_alpha." in name:
                stage = "ssm_beta"
            elif ".ssm_out." in name:
                stage = "ssm_out"
            elif ".attn_" in name:
                stage = "attention_projection"
            else:
                stage = "other_projection"
        elif op == g.HADAMARD:
            stage = "other_hadamard"
        elif op == g.DELTA:
            stage = "recurrent_delta"
        elif op == g.ATTENTION:
            stage = "attention"
        elif op == FUSED_GU:
            raise ValueError("Unexpected gate/up outside router")
        else:
            stage = "other"
        result.append(stage)
    if projecting:
        raise ValueError("Missing expert activation")
    return [*result, "vocabulary"]
