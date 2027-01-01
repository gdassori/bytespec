"""Pinned T-Qwen4 Level Zero target with persistent model allocations."""
from collections import Counter
import ctypes as ct
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import struct
import sys
from time import perf_counter_ns, sleep

from benchmarks.native_runtime import (
    intel_factor, intel_graph, intel_imc, intel_kv, intel_lookup, intel_mtp, intel_oracle, intel_reuse,
    intel_reuse_session, intel_session, intel_siblings,
)
from benchmarks.native_runtime.intel_route import FUSED_GU, optimize
from benchmarks.native_runtime.intel_schedule import (
    BASELINE, DENSE66, FACTORS, HALF_INPUT, HALF_ORDER, KV16, ORACLE4, ORDER, PAIRED, QUAD_DELTA, REUSE_PAIR,
    TRACE_BASELINE, TRACE_KV16, TRACE_ORACLE4, TRACE_REUSE, TRACE_STEPS, TRACE_TUNED, TUNED,
    VERIFY_LISTS, WIDE66, compact_kv, specialize, stages,
)
from benchmarks.native_runtime.decode_worker import COUNT, NO_DRAFT, SEED, VOCAB
from benchmarks.native_runtime.intel_gather import Gather
from speculative.qwen4_shared_repack import _slot

U, Q, P = ct.c_uint32, ct.c_uint64, ct.c_void_p
FRAME = intel_mtp.FRAME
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
        (lib.bs_signed_bytes, Q, [P]),
        (lib.bs_probe, None, [P, U, ct.c_char_p, P, P, P, P]),
        (lib.bs_stream, None, [P, U, P, P, P]),
        (lib.bs_launch_control, None, [P, U, P]),
        (lib.bs_workset, U, [P, U, P, U, P, P]),
        (lib.bs_record, U, [P, U, U, P]),
        (lib.bs_timestamps, None, [P, P, U]),
        (lib.bs_reset, None, [P, P, ct.c_size_t, U]),
        (lib.bs_frames, P, [P, U]),
        (lib.bs_step, Q, [P, U, U, P, P, P]),
        (lib.bs_verify4, Q, [P, U, P, P, P, P, P]),
        (lib.bs_mtp_record, U, [P, U, U, P]),
        (lib.bs_mtp_record_both, U, [P, U, U, P]),
        (lib.bs_mtp_reset, None, [P, P, ct.c_size_t]),
        (lib.bs_mtp_reset_global, None, [P, P, ct.c_size_t]),
        (lib.bs_mtp_reset_mode, None, [P, P, ct.c_size_t, U]),
        (lib.bs_mtp_step, Q, [P, U, U, P, P, P, P]),
        (lib.bs_mtp_corrected, Q, [P, U, P, P, P, P, P, P]),
        (lib.bs_mtp_rank, U, [P, U, U, U]),
        (lib.bs_state, P, [P, U, U]),
        (lib.bs_routes, None, [P, P, U]),
        (lib.bs_destroy, None, [P]),
    ):
        func.restype, func.argtypes = result, args
    return lib


def commands(graph, batch, scale, indices, ops=None):
    bits, = struct.unpack("<I", struct.pack("<f", scale))
    if ops is None:
        ops = graph.programs[intel_graph.BATCHES.index(batch)]
    if sum(op == intel_graph.ROUTE for op, *_ in ops) != 40 or ops[-1][0] != intel_graph.ARGMAX:
        raise ValueError("Expected all 40 target blocks and the full vocabulary")
    commands = [Command(17, 16, batch, 1, 0, (U*32)(graph.hidden, graph.lookup, bits))]
    for op, x, y, z, params, name in ops:
        if op == FUSED_GU:
            if not isinstance(name, tuple) or len(name) != 4 or len(params) != 17:
                raise ValueError("Invalid fused gate/up arguments")
            params = [*params, *(indices[n] for n in name[1:])]
            name = name[0]
        if (op in (intel_graph.MAT, FUSED_GU, DENSE66, WIDE66)) != (name is not None) or any(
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
    name = next(n for n in indices if graph.tensors[n].kind == 67 and
                graph.tensors[n].shape[:2] == (WIDTH, 512) and graph.tensors[n].shape[2] >= 8)
    tensor = graph.tensors[name]
    core.seek(graph.data_base + tensor.offset)
    raw = core.read(ROWS * 432)
    if len(raw) != ROWS * 432:
        raise ValueError("Truncated T3_2 sample")
    rng = Random(165)
    x = (ct.c_float * (2*WIDTH))(*(rng.randrange(-127, 128)/128 for _ in range(2*WIDTH)))
    y = ((ct.c_float * (2*ROWS)) * 2)()
    ticks, wall = (Q*20)(), (Q*20)()
    lib.bs_probe(engine, indices[name], raw, x, y, ticks, wall)
    if bytes(y[0]) != bytes(y[1]) or not all(map(math.isfinite, y[0])):
        raise ValueError("Raw and packed T3_2 projections disagree")
    error = 0.0
    for i in range(64):
        row = i*(ROWS-1)//63
        for slot in range(2):
            ref = reference(raw[row*432:(row+1)*432], x[slot*WIDTH:(slot+1)*WIDTH])
            diff = abs(y[0][slot*ROWS+row]-ref)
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
        fused, self.routing = optimize(g, 1)
        self.stream_index = indices["output_lo.weight"]
        self.indices = indices
        tuned, stats = specialize(fused)
        half, self.specialization = specialize(fused, half=True)
        if stats != dict(self.specialization, fp16_inputs=0):
            raise ValueError("Activation trial changed projection schedule")
        self.programs = {}
        self.labels = {BASELINE: stages(fused), TUNED: stages(tuned)}
        self.compact = compact_kv(tuned)
        for variant, batch, ops in ((BASELINE, 1, fused), (PAIRED, 2, g.programs[1]),
                                    (TUNED, 1, tuned), (HALF_INPUT, 1, half),
                                    (KV16, 1, self.compact)):
            program = commands(g, batch, self.gather.scale, indices, ops)
            self.programs[variant] = program
            self.record(variant, program)
        write(output / "routing.json", self.routing)
        if not self.routing["fused_layers"]:
            raise ValueError("No gate/up contractions for this checkpoint")

    def record(self, variant, program):
        fused = self.lib.bs_record(self.engine, variant, len(program), program)
        expected = self.routing["fused_layers"] if variant != PAIRED else 0
        if fused != expected:
            raise ValueError("Unexpected recorded gate/up count")
        self.counts[variant] = len(program)

    def frame(self, token):
        self.history.append(token)
        raw = self.gather.rows(self.history)
        if len(raw) != FRAME:
            raise ValueError("Invalid embedding frame")
        return raw

    def step(self, token):
        raw = self.frame(token)
        ids = (U*2)()
        elapsed = self.lib.bs_step(self.engine, 1, NO_DRAFT, raw, ids, None)
        if ids[0] >= VOCAB:
            raise ValueError("Invalid Level Zero reply")
        return ids[0], elapsed

    def reset(self, variant):
        self.history = []
        address, length = self.graph.arena.buffer_info()
        self.lib.bs_reset(self.engine, address, length, variant)

    def measure(self, arm="fp16", inputs=None, counter=None):
        if arm in FACTORS:
            variant = FACTORS[arm][0]
            if inputs is None:
                raise ValueError("Factor trials require fixed inputs")
        else:
            variant = {"control": BASELINE, "optimized": TUNED, "half": HALF_INPUT,
                       "fp32": TUNED, "fp16": KV16}[arm]
        if inputs is not None and (arm not in ("fp32", "fp16", *FACTORS) or len(inputs) != COUNT):
            raise ValueError("Expected a full KV replay")
        self.reset(variant)
        begin = perf_counter_ns()
        first, _ = self.step(SEED)
        warm_ns = perf_counter_ns() - begin
        token, tokens, steps, queue = first, [], [], []
        if counter is not None:
            before_counts = counter.snapshot()
        start = perf_counter_ns()
        for i in range(COUNT):
            before = perf_counter_ns()
            token, elapsed = self.step(token if inputs is None else inputs[i])
            steps.append(perf_counter_ns() - before)
            queue.append(elapsed)
            tokens.append(token)
        duration = perf_counter_ns() - start
        if counter is not None:
            self.traffic = counter.delta(before_counts, counter.snapshot())
        result = dict(arm=arm, first_token=first, tokens=tokens, warm_ns=warm_ns,
                      start_ns=start, elapsed_ns=duration,
                      step_ns=steps, queue_ns=queue, submissions=len(queue),
                      dispatches=len(queue)*self.counts[variant], tok_s=COUNT*1e9/duration)

        if inputs is not None:
            result["inputs"] = list(inputs)
        return result

    def stream(self):
        """Check useful bytes read on the inference queue after all replays."""
        ticks, wall, digest = (Q*11)(), (Q*11)(), (U*(4096*128))()
        self.lib.bs_stream(self.engine, self.stream_index, ticks, wall, digest)
        return dict(frequency_hz=self.info[2], timestamp_bits=self.info[4],
                    bytes_read=2**28, warmups=4, ticks=list(ticks), wall_ns=list(wall),
                    checksum_sha256=sha256(digest).hexdigest())

    def trace(self, variant, replay, inputs=None):
        """Profile the same prefix on a separate list with device clock writes."""
        self.record(replay, self.programs[variant])
        self.reset(replay)
        bits = self.info[4]
        if not 16 <= bits <= 64:
            raise ValueError("Invalid GPU timestamp width")
        mask = (1 << bits) - 1
        labels = self.labels[variant]
        stamps = (Q * (len(labels)+1))()
        first, _ = self.step(SEED)
        token, samples = first, []
        started = perf_counter_ns()
        for i in range(TRACE_STEPS if inputs is None else len(inputs)):
            token, elapsed = self.step(token if inputs is None else inputs[i])
            self.lib.bs_timestamps(self.engine, stamps, len(stamps))
            totals = Counter()
            for j, label in enumerate(labels):
                totals[label] += (stamps[j+1]-stamps[j]) & mask
            samples.append(dict(token=token, queue_ns=elapsed, ticks=dict(totals),
                                begin_tick=stamps[0] & mask, end_tick=stamps[-1] & mask))
        return dict(first_token=first, dispatches=dict(Counter(labels)), samples=samples,
                    wall_ns=perf_counter_ns()-started)

    def factors(self, prefix, output):
        """Use separate lists for the crossed trials and the timestamp replays."""
        changed = {}
        for arm, (variant, _) in FACTORS.items():
            ops, changed[arm] = intel_factor.variant(self.compact, arm)
            self.labels[variant] = intel_factor.labels(ops)
            if variant != KV16:
                program = commands(self.graph, 1, self.gather.scale, self.indices, ops)
                self.programs[variant] = program
                self.record(variant, program)
        trials = [self.measure(arm, prefix) for arm in intel_factor.ORDER]
        write(output / "factors.json", dict(changed=changed, trials=trials))
        replays = {arm: self.trace(variant, replay, prefix)
                   for arm, (variant, replay) in FACTORS.items()}
        write(output / "stages.json", dict(frequency_hz=self.info[2], timestamp_bits=self.info[4],
                                            inputs=prefix, replays=replays))

        # No PMU setup, snapshots or timestamp recording in throughput trials.
        with intel_imc.Counter() as counter:
            before = counter.snapshot()
            if before is not None:
                sleep(1)
            idle = counter.delta(before, counter.snapshot())
            sample = self.measure("current", prefix, counter)
        write(output / "traffic.json", dict(idle=idle, decode=self.traffic, trial=sample))

    def oracle_trial(self, arm, inputs, trace=False, routes=None):
        """Use the serial greedy prefix as a perfect, zero-cost proposer."""
        width = 1 if arm == "serial" else 4
        variant = VERIFY_LISTS[arm][int(trace)]
        if routes is not None:
            if variant != TRACE_REUSE:
                raise ValueError("Route capture is restricted to the grouped replay")
            record = (U*intel_reuse.WORDS)()
        self.reset(variant)
        ids = (U*width)()
        if trace:
            labels = self.labels[KV16 if arm in intel_oracle.WIDTHS else variant]
            stamps = (Q * (len(labels)+1))()
            mask = (1 << self.info[4])-1
            samples, hidden_hash = [], sha256()
        hidden = (ct.c_float * (width*8192))() if trace else None
        begin = perf_counter_ns()
        first, _ = self.step(SEED)
        warm = perf_counter_ns()-begin
        steps, queue, tokens = [], [], []
        start = perf_counter_ns()
        for i in range(0, COUNT, width):
            before = perf_counter_ns()
            # Each PLE gather sees only its own causal prefix.
            raw = b"".join(self.frame(t) for t in inputs[i:i+width])
            duration = self.lib.bs_step(self.engine, width, NO_DRAFT, raw, ids, hidden)
            tokens.extend(ids)
            queue.append(duration)
            steps.append(perf_counter_ns()-before)
            if trace:
                hidden_hash.update(hidden)
                self.lib.bs_timestamps(self.engine, stamps, len(stamps))
                ticks = Counter()
                for j, label in enumerate(labels):
                    ticks[label] += (stamps[j+1]-stamps[j]) & mask
                samples.append(dict(token=ids[-1], queue_ns=duration, ticks=dict(ticks),
                                    begin_tick=stamps[0] & mask, end_tick=stamps[-1] & mask))
                if routes is not None:
                    self.lib.bs_routes(self.engine, record, len(record))
                    routes.append(list(record))
        elapsed = perf_counter_ns()-start
        if trace:
            state = sha256()
            for offset, size in self.graph.state_spans:
                ptr = self.lib.bs_state(self.engine, offset, size)
                state.update((ct.c_ubyte * (4*size)).from_address(ptr))
            return dict(first_token=first, tokens=tokens, dispatches=dict(Counter(labels)),
                        start_ns=start, samples=samples, wall_ns=elapsed,
                        state_sha256=state.hexdigest(), hidden_sha256=hidden_hash.hexdigest())
        return dict(arm=arm, inputs=inputs, first_token=first, tokens=tokens, warm_ns=warm,
                    start_ns=start, elapsed_ns=elapsed, step_ns=steps, queue_ns=queue,
                    submissions=len(steps), dispatches=len(steps)*self.counts[variant],
                    tok_s=COUNT*1e9/elapsed)

    def oracle(self, greedy, output):
        # Round FP16 KV before reuse, exactly as in the serial production list.
        ops, routing = optimize(self.graph, 4)
        ops = compact_kv(ops, batch=4)
        expected = dict(self.routing, skipped_groups=4*self.routing["skipped_groups"])
        if routing != expected or intel_factor.labels(ops, batch=4) != self.labels[KV16]:
            raise ValueError("Changed four-position operation sequence")
        program = commands(self.graph, 4, self.gather.scale, self.indices, ops)
        self.record(ORACLE4, program)
        inputs = [greedy["first_token"], *greedy["tokens"][:-1]]
        trials = [self.oracle_trial(arm, inputs) for arm in intel_oracle.ORDER]
        self.record(TRACE_ORACLE4, program)
        replays = {arm: self.oracle_trial(arm, inputs, trace=True) for arm in intel_oracle.WIDTHS}
        write(output / intel_oracle.FILE, dict(method=intel_oracle.METHOD, seed=SEED, trials=trials,
                                               state_spans=self.graph.state_spans, replays=replays))
        return ops

    def record_widths(self):
        """Record only the candidate positions used by each shorter MTP rollout."""
        # Both draft modes share a single recorded QKV target.
        triples = tuple(dict.fromkeys((*intel_mtp.TRIPLES.values(), *intel_mtp.TRACES.values())))
        for batch, variants in ((2, (REUSE_PAIR,)), (3, triples)):
            ops, routing = optimize(self.graph, batch)
            expected = dict(self.routing, skipped_groups=batch*self.routing["skipped_groups"])
            grouped = intel_reuse.grouped(compact_kv(ops, batch=batch), batch=batch)
            labels = intel_reuse.labels(grouped, batch=batch)
            if routing != expected or [k for k in labels if k != "expert_groups"] != self.labels[KV16]:
                raise ValueError("Changed short verification schedule")
            program = commands(self.graph, batch, self.gather.scale, self.indices, grouped)
            if len(program) != 1625 or len(labels) != len(program):
                raise ValueError("Invalid short verification dispatch count")
            shorter, reduced = program, labels
            if batch == 3:
                shared = intel_siblings.share(grouped)
                reduced = intel_reuse.labels(shared, batch=3)
                intel_siblings.validate(labels, reduced)
                shorter = commands(self.graph, batch, self.gather.scale, self.indices, shared)
                if len(shorter) != len(reduced):
                    raise ValueError("Changed sibling dispatch count")
            for variant in variants:
                reuse = variant in intel_mtp.SHORT_LISTS
                self.record(variant, shorter if reuse else program)
                if variant in intel_mtp.TRACES.values():
                    self.labels[variant] = reduced if reuse else labels

    def reuse(self, ops, greedy, output):
        """Cross gate/up and down reuse on the same four-position graph."""
        grouped = intel_reuse.grouped(ops)
        labels = intel_reuse.labels(grouped)
        if [k for k in labels if k != "expert_groups"] != self.labels[KV16]:
            raise ValueError("Grouped schedule changed the underlying operator order")
        program = commands(self.graph, 4, self.gather.scale, self.indices, grouped)
        for arm in intel_reuse_session.GROUPED:
            timed, replay = VERIFY_LISTS[arm]
            self.record(timed, program)
            self.labels[replay] = labels
        # Keep timestamp writes off both timed lists. The sparse and compact
        # traces receive identical proposals, including discarded positions.
        for variant in (QUAD_DELTA, intel_mtp.QUAD_BOTH, *intel_mtp.QUAD_TRACES.values()):
            self.record(variant, program)
            if self.counts[variant] != 1625:
                raise ValueError("Invalid four-position delta dispatch count")
            if variant in intel_mtp.QUAD_TRACES.values():
                self.labels[variant] = labels
        inputs = [greedy["first_token"], *greedy["tokens"][:-1]]
        trials = [self.oracle_trial(arm, inputs) for arm in intel_reuse_session.ORDER]
        routes, replays = [], {}
        for arm in intel_reuse_session.ARMS:
            if arm != "quad":
                self.record(VERIFY_LISTS[arm][1], program)
            replays[arm] = self.oracle_trial(arm, inputs, trace=True,
                                             routes=routes if arm == "both" else None)
        write(output / intel_reuse_session.FILE, dict(method=intel_oracle.METHOD, seed=SEED,
              trials=trials, replays=replays, routes=routes, tiers=intel_reuse.tiers(self.graph, ops)))

    def controls(self, output):
        """Overwrite scratch only after the final decode and timestamped replay."""
        launches = self.counts[KV16]
        wall = (Q*11)()
        self.lib.bs_launch_control(self.engine, launches, wall)
        order = (U*16)(*(intel_factor.ARMS.index(arm) for arm in intel_factor.ORDER))
        results = {}
        for stem, (op, width, rows, count) in intel_factor.WORKSETS.items():
            ids = []
            for code, _, _, _, p, name in self.compact:
                if isinstance(name, str) and name.endswith("." + stem + ".weight"):
                    if code != op or p[2:4] != [width, rows]:
                        raise ValueError("Unexpected working set shape")
                    ids.append(self.indices[name])
            if len(ids) != count or len(set(ids)) != count:
                raise ValueError("Missing distinct working set weights")
            samples = (Q*16)()
            equal = self.lib.bs_workset(self.engine, count, (U*count)(*ids), op, order, samples)
            results[stem] = dict(samples_ns=list(samples), equal=bool(equal), indices=ids)
        write(output / "controls.json", dict(launches=launches, launch_ns=list(wall),
                                              order=list(order), worksets=results))


def run(binary, core_path, table_path, output):
    graph = intel_graph.build(core_path)
    if ((graph.vocab, graph.width, graph.lanes) != (VOCAB, WIDTH, 4) or
            graph.metadata["qwen4exp.expert_count"] != 256 or graph.metadata["qwen4exp.expert_used_count"] != 8):
        raise ValueError("Expected the pinned Qwen4 text graph")
    with core_path.open("rb") as core, table_path.open("rb") as table:
        gather = Gather(graph, core, table)
        lib, info = bind(binary), (Q*5)()
        engine = lib.bs_create(graph.hidden, graph.winners, info)
        try:
            gpu = Target(lib, engine, graph, gather, info)
            gpu.prepare(core, output)
            trials = []
            for i, arm in enumerate(ORDER + HALF_ORDER):
                trial = gpu.measure(arm)
                write(output / f"target-{i}.json", trial)
                trials.append(trial)
            result = dict(schema_version=7, routing=gpu.routing, specialization=gpu.specialization,
                          seed=SEED, target_backend="level_zero", kv="fp32",
                          method="greedy", trials=trials, vendor_id=info[0], device_id=info[1],
                          weight_bytes=gpu.bytes, blocks=40, vocabulary=VOCAB, pack_ns=gpu.pack_ns)
            write(output / "decode.json", result)
            # Keep the 64 measured inputs constant even if rounding changes a prediction.
            prefix = [trials[0]["first_token"], *trials[0]["tokens"][:-1]]
            fixed = [gpu.measure(arm, prefix) for arm in intel_kv.KV_ORDER]
            write(output / "kv.json", dict(active_kv_bytes=intel_kv.ACTIVE_KV_BYTES, trials=fixed))
            greedy = [gpu.measure(), gpu.measure()]
            write(output / "kv-greedy.json", greedy)
            # A separate replay keeps the timestamps out of the throughput trials.
            profile = dict(frequency_hz=info[2], timestamp_bits=info[4],
                           control=gpu.trace(BASELINE, TRACE_BASELINE),
                           optimized=gpu.trace(TUNED, TRACE_TUNED))
            write(output / "trace.json", profile)
            gpu.factors(prefix, output)
            quad = gpu.oracle(greedy[0], output)
            gpu.reuse(quad, greedy[0], output)
            write(output / intel_lookup.FILE, intel_lookup.run(gpu, greedy[0]))
            gpu.record_widths()
            intel_mtp.check_prefix(gpu, greedy[0])
            write(output / intel_mtp.FILE, intel_mtp.run(gpu, core_path, core, Command))
            gpu.controls(output)
            write(output / "stream.json", gpu.stream())
        finally:
            lib.bs_destroy(engine)


if __name__ == "__main__":
    run(*(Path(arg) for arg in sys.argv[1:]))
