"""Read-only views of the pre-verified Qwen4 MTP block and split head."""
from dataclasses import dataclass
from pathlib import Path

from speculative.qwen4_gguf_header import TYPES, read_directory
from speculative.qwen4_mtp_front import FrontWeights
from speculative.qwen4_mtp_inventory import CORE_BYTES, describe_mtp
from speculative.qwen4_mtp_qkv import QKVWeights
from speculative.qwen4_q8_0 import decode_q8_0
from speculative.qwen4_shared_repack import repack

CACHE_LIMIT = 128


@dataclass(frozen=True)
class Mix:
    norm: object
    down: object
    up: object


@dataclass(frozen=True)
class Experts:
    gate: object
    up: object
    down: object


@dataclass(frozen=True)
class DraftWeights:
    front: FrontWeights
    qkv: QKVWeights
    output: object
    ffn: Mix
    router: object
    shared_gate: object
    shared: Experts
    routed: Experts
    selected: int
    head: Mix
    embedding: object
    hi: object
    lo: object
    inverse: object
    base: float
    sections: tuple
    expert_scale: float = 1.0

    def token_row(self, token):
        """Gather a single token, retaining the original quantization scale."""
        import numpy as np
        raw = repack(self.embedding[token].tobytes(), 66)
        codes, scales = decode_q8_0(np.frombuffer(raw, np.uint8).reshape(1, -1))
        return (codes * scales.astype(np.float32)[..., None]).reshape(1, -1)

    def vocabulary(self, chunk_rows=8192, *, high_tier_only=False):
        """Yield Q8_0 constants in physical row order, one bounded graph at a time."""
        import numpy as np
        width = len(self.front.enorm)
        batch = 65536 // (width // 128)  # source block cap in repack()
        shards = ((self.hi, 68),) if high_tier_only else ((self.hi, 68), (self.lo, 66))
        for tensor, kind in shards:
            for start in range(0, len(tensor), chunk_rows):
                rows = tensor[start:start + chunk_rows]
                packed = np.empty((len(rows), width // 32 * 34), np.uint8)
                for j in range(0, len(rows), batch):
                    raw = repack(rows[j:j+batch].tobytes(), kind)
                    packed[j:j+batch] = np.frombuffer(raw, np.uint8).reshape(-1, packed.shape[1])
                yield packed


def load_draft(path):
    """Map one pinned core. The caller verifies its SHA-256 before model loading."""
    import numpy as np

    with Path(path).open("rb") as stream:
        if stream.seek(0, 2) != CORE_BYTES:
            raise ValueError("Unexpected Qwen4 checkpoint length")
        stream.seek(0)
        directory = read_directory(stream, CORE_BYTES)
        inventory = describe_mtp(directory)
        if (inventory["mtp_layer"] != 40 or inventory["output_mode"] != "split"
                or inventory["selected_rotated_tensors"]):
            raise ValueError("Expected the unrotated Qwen4 MTP block and split vocabulary")
        meta = directory.metadata
        required = {"embedding_length": 2048, "attention.head_count": 16,
                    "attention.head_count_kv": 2, "attention.key_length": 256,
                    "attention.value_length": 256, "rope.dimension_count": 64,
                    "rope.dimension_sections": [11, 11, 10, 0], "rope.freq_base": 10000000.,
                    "expert_count": 256, "expert_used_count": 8,
                    "hyper_connection.count": 4, "hyper_connection.low_rank": 256}
        expert_scale = meta.get("qwen4exp.expert_weights_scale", 1)
        if (any(meta.get("qwen4exp." + key) != value for key, value in required.items())
                or meta["qwen4exp.attention.indexer.top_k"] < CACHE_LIMIT
                or meta["qwen4exp.context_length"] < CACHE_LIMIT
                or meta.get("qwen4exp.rope.scaling.type", "none") != "none"
                or meta.get("qwen4exp.rope.scaling.factor", 1) != 1
                or not np.isfinite(expert_scale) or expert_scale < 0
                or meta.get("qwen4exp.attention.scale", 0) not in (0, 1/16)):
            raise ValueError("Unsupported MTP geometry, attention or expert scaling")
        tensors = {t.name: t for t in directory.tensors}

        def view(name, kind, *shape):
            t = tensors[name]
            if t.shape != shape or t.kind != kind:
                raise ValueError("Unexpected tensor geometry: " + name)
            layout = tuple(reversed(shape))
            dtype = {26: "<i4", 0: "<f4"}.get(kind, np.uint8)
            if kind not in (0, 26):
                _, group, size = TYPES[kind]
                layout = (*layout[:-1], layout[-1] // group * size)
            result = np.memmap(stream, dtype=dtype, mode="r", shape=layout,
                               offset=directory.data_base + t.offset)
            if kind == 0 and not np.isfinite(result).all():
                raise ValueError("Nonfinite MTP weight: " + name)
            return result

        def layer(key, *shape, kind=8):
            return view("blk.40." + key + ".weight", kind, *shape)

        def norm(key, size=8192):
            data = np.asarray(layer(key, size, kind=0))
            return data.reshape(4, 2048) if size == 8192 else data

        eps = meta["qwen4exp.attention.layer_norm_rms_epsilon"]
        front = FrontWeights(norm("nextn.enorm", 2048), norm("nextn.hnorm"),
                             layer("nextn.eh_proj", 4096, 2048), norm("hc_attn_norm"),
                             layer("hc_attn_down_inject", 8192, 260),
                             layer("hc_attn_up", 256, 8192), eps)
        qkv = QKVWeights(layer("attn_q", 2048, 8192), layer("attn_k", 2048, 512),
                         layer("attn_v", 2048, 512), norm("attn_q_norm", 256),
                         norm("attn_k_norm", 256), eps)
        ffn = Mix(norm("hc_ffn_norm"), layer("hc_ffn_down_inject", 8192, 260),
                  layer("hc_ffn_up", 256, 8192))
        head = Mix(norm("nextn.hc_head_norm"), layer("nextn.hc_head_down", 8192, 256),
                   layer("nextn.hc_head_up", 256, 8192))
        shared = Experts(layer("ffn_gate_shexp", 2048, 512), layer("ffn_up_shexp", 2048, 512),
                         layer("ffn_down_shexp", 512, 2048))
        routed = Experts(layer("ffn_gate_exps", 2048, 512, 256),
                         layer("ffn_up_exps", 2048, 512, 256),
                         layer("ffn_down_exps", 512, 2048, 256))
        inverse = view("output_inv_perm", 26, 248320)
        if not np.array_equal(np.sort(inverse), np.arange(len(inverse))):
            raise ValueError("Invalid split vocabulary permutation")
        return DraftWeights(front, qkv, layer("attn_output", 4096, 2048), ffn,
                            layer("ffn_gate_inp", 2048, 256, kind=0),
                            layer("ffn_gate_inp_shexp", 2048, 1, kind=0), shared, routed, 8,
                            head, view("token_embd.weight", 66, 2048, 248320),
                            view("output_hi.weight", 68, 2048, 40960),
                            view("output_lo.weight", 66, 2048, 207360), inverse,
                            meta["qwen4exp.rope.freq_base"],
                            tuple(meta["qwen4exp.rope.dimension_sections"]), expert_scale or 1.0)
