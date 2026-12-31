"""Trained Qwen4 block 40 as a private, GPU-only proposer for one to three tokens."""
import ctypes as ct
from hashlib import sha256
from time import perf_counter_ns

from benchmarks.native_runtime import intel_graph, intel_lookup
from benchmarks.native_runtime.decode_session import valid_token
from benchmarks.native_runtime.decode_worker import COUNT, NO_DRAFT, SEED
from benchmarks.native_runtime.intel_schedule import (
    KV16, REUSE_BOTH, REUSE_PAIR, REUSE_TRIPLE, TRIPLE_DELTA, TRIPLE_WIDE, TRIPLE_BOTH,
)

U, Q = ct.c_uint32, ct.c_uint64
HIDDEN = 8192
ROW_BYTES = 1280
HC = ct.c_float * HIDDEN


def matrices(graph):
    names = dict.fromkeys(name for op, *_, name in graph.programs[0] if op == intel_graph.MAT)
    return {name: graph.tensors[name] for name in names}


def commands(graph, indices, command_type):
    full, prime = graph.programs
    if not prime or prime != full[:len(prime)] or prime[-1][0] != intel_graph.ROTATE:
        raise ValueError("Invalid MTP cache prefix")
    result = []
    for op, x, y, z, params, name in full:
        if ((op == intel_graph.MAT) != (name is not None) or len(params) > 32 or
                any(type(v) is not int or not 0 <= v <= 0xffffffff for v in (op, x, y, z, *params))):
            raise ValueError("Invalid MTP command")
        result.append(command_type(op, x, y, z, indices[name] if name else 0, (U*32)(*params)))
    return (command_type*len(result))(*result)


FILE = "mtp4.json"
METHOD = "causal_mtp3_grouped_fp16"
ARMS = ("fp16", "lookup", "grouped", "mtp")
ORDER = tuple(ARMS[(i+j) % 4] for i in range(4) for j in (0, 1, 3, 2))
WIDTHS = {"mtp2": 2, "mtp3": 3, "mtp4": 4}
VARIANTS = {2: REUSE_PAIR, 3: REUSE_TRIPLE, 4: REUSE_BOTH}
DEPTH_ARMS = ("fp16", *WIDTHS)
TRIPLES = {"mtp3": REUSE_TRIPLE, "delta": TRIPLE_DELTA, "wide": TRIPLE_WIDE, "both": TRIPLE_BOTH}


def _balanced(arms):
    # Mirror a balanced four-arm crossover to sample each arm early and late.
    cycle = tuple(arms[(i+j) % 4] for i in range(4) for j in (0, 1, 3, 2))
    return cycle + cycle[::-1]


DEPTH_ORDER = _balanced(DEPTH_ARMS)
TRIPLE_ORDER = _balanced(tuple(TRIPLES))
PACKED_BYTES = 987_115_520
FULL, PRIME = 41, 12


class Draft:
    """Use a second Level Zero engine with its own command lists, scratch and KV."""

    def __init__(self, lib, engine, graph, gather):
        self.lib, self.engine = lib, engine
        self.graph, self.gather = graph, gather
        self.output = U()

    def prepare(self, core, command_type):
        graph = self.graph
        indices = {}
        size = 0
        for name, tensor in matrices(graph).items():
            shape = tensor.shape + (1,)*(3-len(tensor.shape))
            size = self.lib.bs_weight(self.engine, core.fileno(), graph.data_base+tensor.offset,
                                      tensor.n_bytes, tensor.kind, *shape)
            indices[name] = len(indices)
        if size != PACKED_BYTES or len(indices) != 20:
            raise ValueError("Unexpected MTP weight layout")
        program = commands(graph, indices, command_type)
        for prime, count in enumerate((FULL, PRIME)):
            if (len(graph.programs[prime]) != count or
                    self.lib.bs_mtp_record(self.engine, prime, count, program) != count):
                raise ValueError("Invalid MTP recording")
        return size

    def reset(self):
        self.lib.bs_mtp_reset(self.engine, *self.graph.arena.buffer_info())

    def step(self, position, token, hc, output=None):
        raw = self.gather.token_row(token)
        if len(raw) != ROW_BYTES:
            raise ValueError("Invalid MTP embedding")
        prime = output is None
        result = None if prime else ct.byref(self.output)
        ns = self.lib.bs_mtp_step(self.engine, position, int(prime), raw, hc, result, output)
        token = None if prime else self.output.value
        if not prime and not valid_token(token):
            raise ValueError("Invalid proposal")
        return token, ns


def _rebuild(draft, inputs, residuals):
    """Predict every successor from a clean cache and true preceding target states."""
    draft.reset()
    out = HC()
    return [draft.step(i, token, residuals[i], out)[0] for i, token in enumerate(inputs)]


def decode(target, draft, *, arm="mtp", replay=False):
    """Generate from the seed. Only target winners may extend the committed prefix."""
    if arm in TRIPLES:
        width, variant = 3, TRIPLES[arm]
    else:
        width = 4 if arm == "mtp" else WIDTHS[arm]
        variant = VARIANTS[width]
    target.reset(variant)
    draft.reset()
    ids, committed = (U*width)(), U()
    history = (HC*width)()
    tentative = (HC*(width-1))()
    begin = perf_counter_ns()
    target.lib.bs_step(target.engine, 1, NO_DRAFT, target.frame(SEED), ids, history)
    first = ids[0]
    warm = perf_counter_ns() - begin
    emitted, steps, queue, blocks = [], [], [], []
    if replay:
        states = [HC.from_buffer_copy(history[0])]
        digest = sha256()
    token, hc = first, history[0]
    start = perf_counter_ns()
    while len(emitted) < COUNT:
        before = perf_counter_ns()
        pos = len(emitted)
        proposals, predict_ns, prime_ns = [], [], []
        if pos + width <= COUNT:
            candidate, residual = token, hc
            for j in range(width-1):
                candidate, ns = draft.step(pos+j, candidate, residual, tentative[j])
                proposals.append(candidate)
                predict_ns.append(ns)
                residual = tentative[j]
        after_draft = perf_counter_ns()
        raw = b"".join(target.frame(t) for t in (token, *proposals))
        after_gather = perf_counter_ns()
        proposal_ids = (U*(width-1))(*proposals) if proposals else None
        batch = 1 + len(proposals)
        ns = target.lib.bs_verify4(target.engine, batch, proposal_ids, raw, ids, history,
                                   ct.byref(committed))
        n = committed.value
        if not 1 <= n <= batch:
            raise ValueError("Invalid committed prefix")
        del target.history[pos+1+n:]
        emitted.extend(ids[:n])
        # The first pair used a true target residual. Replace each accepted
        # successor's speculative cache row with its verified predecessor HC.
        # Rejected rows lie beyond the next causal mask and are overwritten.
        before_prime = perf_counter_ns()
        for j in range(1, n):
            _, dt = draft.step(pos+j, ids[j-1], history[j-1])
            prime_ns.append(dt)
        after_prime = perf_counter_ns()
        if proposals:
            blocks.append(dict(cursor=pos, proposals=proposals, winners=list(ids), committed=n,
                               predict_ns=predict_ns, prime_ns=prime_ns, gather_ns=after_gather-after_draft,
                               draft_wall_ns=after_draft-before, prime_wall_ns=after_prime-before_prime))
        token, hc = ids[n-1], history[n-1]
        if replay:
            for j in range(n):
                states.append(HC.from_buffer_copy(history[j]))
                digest.update(history[j])
        queue.append(ns)
        steps.append(perf_counter_ns()-before)
    elapsed = perf_counter_ns()-start
    result = dict(first_token=first, tokens=emitted, blocks=blocks, start_ns=start, elapsed_ns=elapsed)
    if replay:
        return dict(result, state_sha256=intel_lookup._state(target), hidden_sha256=digest.hexdigest(),
                    teacher=_rebuild(draft, [first, *emitted[:-1]], states))
    passes = len(blocks)
    target_calls = target.counts[variant]*passes + target.counts[KV16]*(len(steps)-passes)
    draft_calls = (width-1)*FULL*passes + PRIME*sum(len(b["prime_ns"]) for b in blocks)
    return dict(result, arm=arm, warm_ns=warm, step_ns=steps, queue_ns=queue,
                submissions=len(steps), dispatches=target_calls, draft_dispatches=draft_calls,
                tok_s=COUNT*1e9/elapsed)


def run(target, core_path, core, command_type):
    from benchmarks.native_runtime import intel_mtp_graph
    start = perf_counter_ns()
    graph = intel_mtp_graph.build(core_path)
    info = (Q*5)()
    lib = target.lib
    engine = lib.bs_create(graph.hidden, graph.winners, info)
    try:
        if list(info) != list(target.info):
            raise ValueError("MTP and target device properties differ")
        draft = Draft(lib, engine, graph, target.gather)
        resident = draft.prepare(core, command_type)
        setup = perf_counter_ns()-start
        trials = []
        for arm in ORDER:
            if arm == "fp16":
                trial = target.measure()
            elif arm == "mtp":
                trial = decode(target, draft)
            else:
                trial = intel_lookup.decode(target, grouped=arm == "grouped")
            trials.append(trial)
        grouped = intel_lookup.decode(target, grouped=True, replay=True)
        mtp = decode(target, draft, replay=True)
        depth_trials = [target.measure() if arm == "fp16" else decode(target, draft, arm=arm)
                        for arm in DEPTH_ORDER]
        replays = {arm: decode(target, draft, arm=arm, replay=True) for arm in WIDTHS}
        triple_trials = [decode(target, draft, arm=arm) for arm in TRIPLE_ORDER]
        triple_replays = {arm: decode(target, draft, arm=arm, replay=True) for arm in TRIPLES}
        return dict(method=METHOD, seed=SEED, backend="level_zero", draft_rows=40960,
                    weight_bytes=resident, full=FULL, prime=PRIME, setup_ns=setup,
                    trials=trials, grouped=grouped, mtp=mtp,
                    depth=dict(trials=depth_trials, replays=replays),
                    triple=dict(trials=triple_trials, replays=triple_replays))
    finally:
        lib.bs_destroy(engine)
