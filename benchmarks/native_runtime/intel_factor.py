"""Cross shared-expert and channel-mixer kernel selection with the same FP16 KV."""
from benchmarks.native_runtime import intel_graph as g
from benchmarks.native_runtime.intel_route import FUSED_GU
from benchmarks.native_runtime.intel_schedule import DENSE66, WIDE66


ARMS = ("current", "shared", "mixer", "both")
# Williams design: every arm occurs once per column, and every ordered
# transition occurs exactly once within the four rows.
ORDER = tuple(ARMS[(row + i) % 4] for row in range(4) for i in (0, 1, 3, 2))


# Projection stem, kernel, input width, output rows and distinct matrices.
WORKSETS = {
    "hc_ffn_down_inject": (WIDE66, 8192, 260, 40),
    "hc_ffn_up": (DENSE66, 256, 8192, 40),
    "ffn_gate_shexp": (WIDE66, 2048, 512, 40),
    "ffn_down_shexp": (DENSE66, 512, 2048, 40),
    "attn_qkv_gate": (DENSE66, 2048, 12288, 30),
    "ssm_out": (DENSE66, 4096, 2048, 30),
}


def _targets():
    mixer = ("mixer", DENSE66, 256, 8192)
    targets = {"output_hc_up.weight": mixer}
    for layer in range(40):
        prefix = f"blk.{layer}."
        for stem in ("hc_ffn", "hc_attn"):
            targets[prefix + stem + "_up.weight"] = mixer
        for stem in ("gate", "up"):
            targets[prefix + "ffn_" + stem + "_shexp.weight"] = ("shared", WIDE66, 2048, 512)
        targets[prefix + "ffn_down_shexp.weight"] = ("shared", DENSE66, 512, 2048)
    return targets


def variant(ops, arm):
    """Restore only the selected U27_1 projections to the original mat66 ABI."""
    if arm not in ARMS:
        raise ValueError("Unknown projection experiment arm")
    targets = _targets()
    seen = set()
    result = []
    changed = 0
    for op, x, y, z, p, name in ops:
        if isinstance(name, str) and name in targets:
            group, kernel, width, rows = targets[name]
            if (name in seen or (op, x, y, z) != (kernel, rows, 1, 1)
                    or not isinstance(p, list) or len(p) != 14
                    or not all(type(n) is int for n in (op, x, y, z, *p))
                    or p[2:] != [width, rows, 1, 66, width // 128 * 80, 0, 0, 0, 0, 0, 0, 0]
                    or not 0 <= p[0] <= g.ARENA_FLOATS - width
                    or not 0 <= p[1] <= g.ARENA_FLOATS - rows
                    or (p[0] < p[1] + rows and p[1] < p[0] + width)):
                raise ValueError(f"Unexpected projection geometry for {name}")
            seen.add(name)
            if arm in (group, "both"):
                op = g.MAT
                changed += 1
                result.append((op, x, y, z, p[:11], name))
                continue
        elif isinstance(name, str) and name.endswith((".ffn_gate_shexp.weight", ".ffn_up_shexp.weight",
                                                     ".ffn_down_shexp.weight", ".hc_ffn_up.weight",
                                                     ".hc_attn_up.weight")):
            raise ValueError(f"Unexpected projection outside the target layers: {name}")
        result.append((op, x, y, z, p.copy(), name))
    if len(seen) != len(targets):
        raise ValueError("Incomplete shared-expert or channel-mixer schedule")
    return result, changed


_OPERATIONS = {
    g.NORMALIZE: "channel_mixer_normalize", g.LOW_RANK: "channel_mixer_low_rank",
    g.MIX: "channel_mixer_mix", g.SCATTER: "channel_mixer_scatter",
    g.HADAMARD: "hadamard", g.ROUTE: "selection", g.REDUCE: "expert_reduce",
    g.CONVOLVE: "ssm_convolution", g.DELTA: "ssm_delta", g.GATE: "ssm_gate",
    g.ROTATE: "attention_kv", g.ATTENTION: "attention",
    g.PLE_GATE: "ple_gate", g.PLE_ADD: "ple_add",
    g.ARGMAX: "vocabulary_argmax", FUSED_GU: "expert_gate_up",
}
_PROJECTIONS = {
    "output_hi": "vocabulary_hi", "output_lo": "vocabulary_lo",
    "ffn_gate_shexp": "shared_gate", "ffn_up_shexp": "shared_up",
    "ffn_down_shexp": "shared_down", "ffn_gate_inp_shexp": "shared_router",
    "ffn_gate_inp": "router_mat", "ffn_down_exps": "expert_down",
    "attn_qkv_gate": "ssm_qkv", "ssm_beta_alpha": "ssm_beta", "ssm_out": "ssm_out",
    "attn_q": "attention_q", "attn_k": "attention_k", "attn_v": "attention_v",
    "attn_output": "attention_output", "ple_key": "ple_key", "ple_value": "ple_value",
    "hc_attn_up": "channel_mixer_up", "hc_ffn_up": "channel_mixer_up",
    "output_hc_up": "channel_mixer_up", "hc_attn_down_inject": "channel_mixer_down",
    "hc_ffn_down_inject": "channel_mixer_down", "output_hc_down": "channel_mixer_down",
}


def labels(ops, batch=1):
    """One label per timed dispatch, independent of projection implementation."""
    result = ["embed"]
    for op, _, y, _, _, name in ops:
        if op in (g.MAT, WIDE66, DENSE66):
            stem = name.removesuffix(".weight").rsplit(".", 1)[-1]
            stage = _PROJECTIONS.get(stem)
        elif op == g.SWIGLU:
            stage = {batch: "shared_swiglu", 8*batch: "expert_swiglu"}.get(y)
        else:
            stage = _OPERATIONS.get(op)
        if stage is None:
            raise ValueError(f"Unexpected replay operation {op} for {name}")
        result.append(stage)
    return [*result, "winner"]
