"""Record the unrotated Qwen4 next-token block in a separate GPU arena."""
from array import array
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

from benchmarks.native_runtime import intel_graph as g
from speculative.qwen4_gguf_header import read_directory

PAIR = 96
WINNER = 18
LAYER = "blk.40."


@dataclass
class DraftGraph(g.Graph):
    norm_sha256: dict[str, str]


class _Draft(g._Recorder):
    def _configure(self, metadata):
        super()._configure(metadata)
        if ((self.layers, self.d, self.lanes, self.rank, self.heads, self.kv, self.key,
             self.experts, self.active, self.expert_width, self.shared)
                != (41, 2048, 4, 256, 16, 2, 256, 256, 8, 512, 512)
                or self.base != g._bits(1e7)
                or metadata.get("qwen4exp.rope.scaling.type", "none") != "none"
                or metadata.get("qwen4exp.rope.scaling.factor", 1) != 1
                or metadata.get("qwen4exp.attention.scale", 0) not in (0, 1/16)):
            raise ValueError("Unsupported Intel MTP geometry or attention scale")
        if any(name.startswith(LAYER) for name in self.blocks):
            raise ValueError("Expected unrotated MTP tensors")
        if any(LAYER + "ffn_" + name + ".weight" in self.tensors for name in
               ("gate_up_exps", "gate_exps_hi", "up_exps_hi", "down_exps_hi")):
            raise ValueError("Expected separate single-tier MTP experts")

    def _vector(self, name, count):
        tensor = self.tensors[name]
        if tensor.kind != 0 or tensor.shape != (count,):
            raise ValueError(f"Invalid MTP normalization vector {name}")
        return super()._vector(name, count)

    def _project(self, name, x, y, width, rows, depth=1, selection=0, mapping=0, per_slot=False):
        if name == "output_hi.weight":
            kind = 68
        elif name in (LAYER + "ffn_gate_inp.weight", LAYER + "ffn_gate_inp_shexp.weight"):
            kind = 0
        else:
            kind = 8
        if self.tensors[name].kind != kind:
            raise ValueError(f"Unexpected MTP projection type {name}")
        super()._project(name, x, y, width, rows, depth, selection, mapping, per_slot)

    def build(self):
        if (self.vocab, self.hi) != (248320, 40960):
            raise ValueError("Unexpected MTP vocabulary")
        self.check()
        self.program = []
        self.batch = 1
        # The MTP reset selects the residual normalization axis. Both modes
        # use the same learned gains and the same paired projection layout.
        front = LAYER + "nextn."
        concat = self._scratch(2 * self.d, self.lanes)
        self._op(PAIR, self.lanes, 1, self.hidden, concat,
                 self._vector(front + "enorm.weight", self.d),
                 self._vector(front + "hnorm.weight", self.size), self.eps)
        # The two rows in each mat8 invocation are HC lanes of one token.
        self.batch = 2
        for lane in (0, 2):
            self._project(front + "eh_proj.weight", concat + lane * 2 * self.d,
                          self.hidden + lane * self.d, 2 * self.d, self.d)
        self.batch = 1
        self.top = g.ARENA_FLOATS

        x, down = self._mix(LAYER + "hc_attn_")
        self._inject(self._attention(LAYER, x), down)
        # Priming with a verified token needs only the KV writes, including
        # normalization and RoPE. A later prediction overwrites all scratch.
        stop = next(i + 1 for i, cmd in enumerate(self.program) if cmd[0] == g.ROTATE)
        prime = self.program[:stop]
        x, down = self._mix(LAYER + "hc_ffn_")
        self._inject(self._ffn(LAYER + "ffn_", x), down)
        x, _ = self._mix(front + "hc_head_", head=True)
        upper = self._dense("output_hi", x, self.d, self.hi)
        # Logical token IDs are permuted. The high physical tier is a
        # shortlist for proposals only. The target still scores both tiers.
        self._op(g.ARGMAX, g.TILES, 1, upper, 0, self.perm, self.winners, self.vocab, self.hi, 1)
        self._op(WINNER, 1, 1, self.winners)
        # A core-file digest alone cannot identify a shared draft head
        # across quantizations. Hash only the decoded FP32 gain vectors.
        hashes = {}
        for name in ("nextn.hnorm", "hc_attn_norm", "hc_ffn_norm"):
            offset, count = self.persistent[LAYER + name + ".weight"]
            hashes[name] = sha256(self.arena[offset:offset + count]).hexdigest()
        return DraftGraph(self.arena, self.hidden, self.lookup, self.winners, [self.program, prime],
                          self.tensors, self.directory.data_base, self.directory.metadata,
                          self.vocab, self.d, self.lanes, tuple(self.state_spans), hashes)


def build(core_path, check=lambda: None):
    """Build full prediction and KV-only prefix programs from a verified core."""
    if sys.byteorder != "little" or array("f").itemsize != 4 or array("i").itemsize != 4:
        raise ValueError("Expected little-endian FP32 and INT32")
    with Path(core_path).open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(0)
        directory = read_directory(stream, size, check)
        try:
            return _Draft(stream, directory, check).build()
        except KeyError as exc:
            raise ValueError(f"Missing MTP tensor or field {exc}") from exc
