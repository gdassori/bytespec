"""Classify dispatches in the instrumented replay, outside timed decode."""
from benchmarks.native_runtime import intel_graph as g
from benchmarks.native_runtime.intel_route import FUSED_GU

ORDER = ("split", "fused", "fused", "split") * 2
TRACE_STEPS = 8
SPLIT, PAIRED, FUSED, TRACE_SPLIT, TRACE_FUSED = range(5)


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
        elif op == g.MAT:
            if params[7]:
                stage = "expert_down"
            elif name in ("output_hi.weight", "output_lo.weight"):
                stage = "vocabulary"
            elif "_shexp." in name:
                stage = "shared_expert"
            elif ".hc_" in name or name.startswith("output_hc_"):
                stage = "channel_mixer"
            elif name.endswith(".ffn_gate_inp.weight"):
                stage = "router"
            elif ".ple_" in name:
                stage = "ple_projection"
            elif ".attn_" in name or ".ssm_" in name:
                stage = "attention_ssm_projection"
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
