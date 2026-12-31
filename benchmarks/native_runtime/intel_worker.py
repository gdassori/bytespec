"""Pinned T-Qwen4 Level Zero target with persistent model allocations."""
import ctypes as ct
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys
from time import perf_counter_ns

from benchmarks.native_runtime import intel_graph, intel_session
from benchmarks.native_runtime.decode_worker import NO_DRAFT, SEED, VOCAB, measure
from benchmarks.native_runtime.intel_gather import Gather
from speculative.qwen4_shared_repack import _slot

U, Q, P = ct.c_uint32, ct.c_uint64, ct.c_void_p
FRAME = 3456
ROWS = 4096
WIDTH = 2048


class Command(ct.Structure):
    _fields_ = [(key, U) for key in ("op", "x", "y", "z", "weight")] + [("params", U*32)]


def bind(path):
    # Only the supervised worker loads the exact, previously hashed artifact.
    lib = ct.CDLL(str(path))
    for func, result, args in (
        (lib.bs_create, P, [U, U, P]),
        (lib.bs_weight, Q, [P, ct.c_int, Q, Q, U, U, U, U]),
        (lib.bs_probe, None, [P, U, ct.c_char_p, P, P, P, P]),
        (lib.bs_record, None, [P, U, U, P]),
        (lib.bs_reset, None, [P, P, ct.c_size_t]),
        (lib.bs_step, Q, [P, U, U, ct.c_char_p, P, P]),
        (lib.bs_destroy, None, [P]),
    ):
        func.restype, func.argtypes = result, args
    return lib


def commands(graph, batch, scale, indices):
    bits, = struct.unpack("<I", struct.pack("<f", scale))
    ops = graph.programs[batch-1]
    if sum(op == intel_graph.ROUTE for op, *_ in ops) != 40 or ops[-1][0] != intel_graph.ARGMAX:
        raise ValueError("Expected all 40 target blocks and the full vocabulary")
    commands = [Command(17, 16, batch, 1, 0, (U*32)(graph.hidden, graph.lookup, bits))]
    for op, x, y, z, params, name in ops:
        if (op == intel_graph.MAT) != (name is not None) or any(
                type(p) is not int or not 0 <= p <= 0xffffffff for p in [op, x, y, z, *params]):
            raise ValueError("Invalid command arguments")
        commands.append(Command(op, x, y, z, indices[name] if name else 0, (U*32)(*params)))
    commands.append(Command(18, 1, batch, 1, 0, (U*32)(graph.winners)))
    return (Command*len(commands))(*commands)


def reference(row, x):
    """Scalar T3_2 projection directly from the original GGUF digits."""
    terms = []
    for b in range(16):
        base, group = 108*(b//4), b%4
        code = row[base+group]
        scale = 2**((code-328)/32) if code else 0
        for col in range(128):
            byte, digit = _slot(col)
            pos = 4 + 2*group + byte if byte < 2 else 12 + 24*group + byte-2
            value = (((row[base+pos] * (3**digit)) & 255)*3 >> 8) - 1
            terms.append(scale * value * float(x[b*128+col]))
    return math.fsum(terms)


def probe(lib, engine, info, core, graph, indices):
    """Compare two layouts of the same eight physical experts before decode."""
    import numpy as np

    name = next(n for n in indices if graph.tensors[n].kind == 67 and
                graph.tensors[n].shape[:2] == (WIDTH, 512) and graph.tensors[n].shape[2] >= 8)
    tensor = graph.tensors[name]
    core.seek(graph.data_base + tensor.offset)
    raw = core.read(ROWS * 432)
    if len(raw) != ROWS * 432:
        raise ValueError("Truncated T3_2 sample")
    rng = np.random.default_rng(165)
    x = rng.integers(-127, 128, size=(2, WIDTH), dtype=np.int32).astype(np.float32) / 128
    y = np.empty((2, 2, ROWS), dtype=np.float32)
    ticks, wall = (Q*20)(), (Q*20)()
    lib.bs_probe(engine, indices[name], raw, x.ctypes.data, y.ctypes.data, ticks, wall)
    if not np.isfinite(y).all() or not np.array_equal(y[0].view(np.uint32), y[1].view(np.uint32)):
        raise ValueError("Raw and packed T3_2 projections disagree")
    error = 0.0
    for i in range(64):
        row = i*(ROWS-1)//63
        for slot in range(2):
            ref = reference(raw[row*432:(row+1)*432], x[slot])
            diff = abs(float(y[0,slot,row])-ref)
            if diff > 2e-5 + 2e-5 * abs(ref):
                raise ValueError("T3_2 GPU result disagrees with scalar CPU")
            error = max(error, diff)
    record = dict(vendor=info[0], device=info[1], frequency_hz=info[2], timestamp_bits=info[3],
                  samples=[dict(arm=arm, ticks=t, wall_ns=w) for arm, t, w in
                           zip(intel_session.ORDER, ticks, wall, strict=True)])
    return dict(raw=record, summary=intel_session.timings(record)["summary"], tensor=name,
                raw_sha256=sha256(raw).hexdigest(), x_sha256=sha256(x).hexdigest(),
                y_sha256=[sha256(a).hexdigest() for a in y], compared=2*ROWS, cpu_checked=128,
                cpu_max_abs_error=error, width=WIDTH, rows=ROWS, batch=2, warmups=16,
                raw_weight_bytes=len(raw), packed_weight_bytes=ROWS*528)


def write(path, record):
    with path.open("x") as f:
        json.dump(record, f, allow_nan=False)


class Target:
    def __init__(self, lib, engine, graph, gather, info):
        self.lib, self.engine, self.graph, self.gather = lib, engine, graph, gather
        self.info = info
        self.counts = {}

    def prepare(self, core, output):
        g = self.graph
        indices = {}
        start = perf_counter_ns()
        self.bytes = 0
        for op, _, _, _, _, name in g.programs[0]:
            if op != intel_graph.MAT or name in indices:
                continue
            tensor = g.tensors[name]
            shape = tensor.shape + (1,)*(3-len(tensor.shape))
            self.bytes = self.lib.bs_weight(self.engine, core.fileno(), g.data_base+tensor.offset,
                                            tensor.n_bytes, tensor.kind, *shape)
            indices[name] = len(indices)
        self.pack_ns = perf_counter_ns()-start
        trial = probe(self.lib, self.engine, self.info, core, g, indices)
        write(output / "intel-t3.json", trial)
        for batch in (1, 2):
            program = commands(g, batch, self.gather.scale, indices)
            self.lib.bs_record(self.engine, batch, len(program), program)
            self.counts[batch] = len(program)

    def step(self, token, proposal=None):
        import numpy as np

        batch = 1 if proposal is None else 2
        self.history.append(token)
        raw = self.gather.rows(self.history)
        if batch == 2:
            self.history.append(proposal)
            raw += self.gather.rows(self.history)
        if len(raw) != FRAME*batch:
            raise ValueError("Invalid embedding frame")
        ids = (U*2)()
        values = np.empty((batch, 4, WIDTH), dtype=np.float32)
        elapsed = self.lib.bs_step(self.engine, batch, NO_DRAFT if proposal is None else proposal,
                                   raw, ids, values.ctypes.data)
        accepted = ids[0] == proposal
        if batch == 2 and not accepted:
            self.history.pop()
        if not np.isfinite(values[:1+accepted]).all() or any(i >= VOCAB for i in ids[:1+accepted]):
            raise ValueError("Invalid Level Zero reply")
        if len(self.history) > 1:
            self.queue_ns.append(elapsed)
            self.dispatches += self.counts[batch]
            self.pairs += batch-1
        return (ids[0], values[0]), (ids[1], values[1]) if accepted else None

    def measure(self, draft=None):
        self.history, self.queue_ns = [], []
        self.dispatches = self.pairs = 0
        address, length = self.graph.arena.buffer_info()
        self.lib.bs_reset(self.engine, address, length)
        arm, proposed, accepted = measure(self.step, draft)
        calls = len(self.queue_ns)
        placement = dict(vendor_id=self.info[0], device_id=self.info[1], weight_bytes=self.bytes,
                         submissions=calls, dispatches=self.dispatches, queue_ns=self.queue_ns,
                         blocks=40, vocabulary=VOCAB)
        arm["profile"] = dict(positions=calls+self.pairs, pairs=self.pairs, level_zero=placement)
        return arm, proposed, accepted


def run(binary, core_path, table_path, output):
    graph = intel_graph.build(core_path)
    if ((graph.vocab, graph.width, graph.lanes) != (VOCAB, WIDTH, 4) or
            graph.metadata["qwen4exp.expert_count"] != 256 or graph.metadata["qwen4exp.expert_used_count"] != 8):
        raise ValueError("Expected the pinned Qwen4 text graph")
    with core_path.open("rb") as core, table_path.open("rb") as table:
        gather = Gather(graph, core, table)
        lib, info = bind(binary), (Q*4)()
        engine = lib.bs_create(graph.hidden, graph.winners, info)
        try:
            gpu = Target(lib, engine, graph, gather, info)
            gpu.prepare(core, output)
            target, _, _ = gpu.measure()
            write(output / "target-control.json", target)
            from speculative.qwen4_mtp_draft import MtpDraft
            begin = perf_counter_ns()
            draft = MtpDraft(core_path, device="NPU", high_tier_only=True)
            setup = perf_counter_ns()-begin
            verified, proposed, accepted = gpu.measure(draft)
            result = dict(schema_version=4, seed=SEED, target_backend="level_zero", kv="fp32",
                          method="batch-two-depth-one", target=target, verified=verified,
                          proposed=proposed, accepted=accepted, npu=draft.details(),
                          setup_ns=setup, pack_ns=gpu.pack_ns)
            write(output / "decode.json", result)
        finally:
            lib.bs_destroy(engine)


if __name__ == "__main__":
    run(*(Path(arg) for arg in sys.argv[1:]))
