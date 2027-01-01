"""Trained Qwen4 block 40 as a private, GPU-only proposer for one to three tokens."""
from collections import Counter
import ctypes as ct
import struct
from hashlib import sha256
from time import perf_counter_ns

from benchmarks.native_runtime import intel_graph, intel_lookup, intel_reuse
from benchmarks.native_runtime.decode_session import valid_token
from benchmarks.native_runtime.decode_worker import COUNT, NO_DRAFT, SEED
from benchmarks.native_runtime.intel_schedule import (
    KV16, QUAD_BOTH, QUAD_DELTA, REUSE_BOTH, REUSE_PAIR,
    TRIPLE_BASE, TRIPLE_BOTH, TRIPLE_FIXED, TRIPLE_DOWN4,
    TRIPLE_QKV_PLANES, TRIPLE_SELECTIVE4,
    TRACE_BASE3, TRACE_QKV_PLANES, TRACE_SELECTIVE4, TRACE_QUAD_DELTA, TRACE_QUAD_BOTH,
)

U, Q = ct.c_uint32, ct.c_uint64
HIDDEN = 8192
ROW_BYTES = 1280
FRAME = 3456
DRAFT_ROWS = 40960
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
METHOD = "causal_mtp3_qkv_norm_fp16"
NORM_ARMS = ("qkv_planes", "qkv_global")
NORM_ORDER = (NORM_ARMS + NORM_ARMS[::-1]) * 4
# Archived final-pair comparison. The active trial uses a serial tail.
TAIL_LISTS = {"fixed2": TRIPLE_FIXED, "down4_pair": TRIPLE_DOWN4}
TAIL_ARMS = tuple(TAIL_LISTS)
TAIL_ORDER = ("fixed2", "down4_pair", "down4_pair", "fixed2") * 4
ARMS = ("fp16", "lookup", "grouped", "mtp")
ORDER = tuple(ARMS[(i+j) % 4] for i in range(4) for j in (0, 1, 3, 2))
WIDTHS = {"mtp2": 2, "mtp3": 3, "mtp4": 4}
VARIANTS = {2: REUSE_PAIR, 3: TRIPLE_BASE, 4: REUSE_BOTH}
DEPTH_ARMS = ("fp16", *WIDTHS)
TRIPLES = {"base": TRIPLE_BASE, "qkv_planes": TRIPLE_QKV_PLANES,
           "qkv_quad": TRIPLE_QKV_PLANES, "selective4": TRIPLE_SELECTIVE4}
TRACES = {"base": TRACE_BASE3, "qkv_planes": TRACE_QKV_PLANES,
          "qkv_quad": TRACE_QKV_PLANES, "selective4": TRACE_SELECTIVE4}
SHORT_ARMS = ("qkv_planes", "qkv_quad", "selective4")
MIRROR_ORDER = SHORT_ARMS[::-1]
SHORT_LISTS = frozenset(table[arm] for table in (TRIPLES, TRACES) for arm in SHORT_ARMS)
QUADS = {"op9": REUSE_BOTH, "delta16": QUAD_DELTA}
MATCHED_WIDTHS = {"both": 3, "quad_both": 4}
MATCHED_ORDER = ("both", "quad_both", "quad_both", "both") * 4
QUAD_TRACES = {"delta16": TRACE_QUAD_DELTA, "quad_both": TRACE_QUAD_BOTH}


def _balanced(arms):
    # Each Williams square covers every ordered pair once within rows.
    # Mirror each four-arm square to collect eight trials per arm.
    n = len(arms)
    offsets = (0, 1, 3, 2)
    cycle = tuple(arms[(i+j) % n] for i in range(n) for j in offsets)
    return cycle + cycle[::-1]


DEPTH_ORDER = _balanced(DEPTH_ARMS)
TRIPLE_ORDER = _balanced(tuple(TRIPLES))
PACKED_BYTES = 987_115_520
FULL, PRIME = 41, 12
# One signed U27_1 copy per mixer up and QKV matrix. Each block has
# 128 columns in 82 bytes, including the original binary16 scale.
SIGNED_BYTES = (81*8192*2 + 30*12288*16)*82


def _shared(engine, size):
    """Borrow a bounded view of this engine's synchronous Level Zero input."""
    address = engine.lib.bs_frames(engine.engine, size)
    if not address:
        raise ValueError("Missing GPU input buffer")
    return (ct.c_ubyte*size).from_address(address)


def _frames(target, tokens, shared):
    if shared is None:
        return b"".join(target.frame(t) for t in tokens)
    rows = memoryview(shared).cast("B")
    for i, token in enumerate(tokens):
        target.history.append(token)
        target.gather.rows_into(target.history, rows[i*FRAME:(i+1)*FRAME])
    return shared


class Draft:
    """Use a second Level Zero engine with its own command lists, scratch and KV."""

    def __init__(self, lib, engine, graph, gather):
        self.lib, self.engine = lib, engine
        self.graph, self.gather = graph, gather
        self.output = U()
        self.quad_ready = False

    def prepare(self, core, command_type, *, quad=False):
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
        record = self.lib.bs_mtp_record_both if quad else self.lib.bs_mtp_record
        for prime, count in enumerate((FULL, PRIME)):
            if len(graph.programs[prime]) != count or record(
                    self.engine, prime, count, program) != count-int(quad):
                raise ValueError("Invalid MTP recording")
        self.quad_ready = quad
        return size

    def reset(self, direct=False, *, quad=False, global_norm=False):
        if global_norm:
            if quad:
                raise ValueError("Global MTP normalization requires paired ingress")
            self.lib.bs_mtp_reset_global(self.engine, *self.graph.arena.buffer_info())
        elif quad:
            if not self.quad_ready:
                raise ValueError("Quad MTP ingress was not recorded")
            self.lib.bs_mtp_reset_mode(self.engine, *self.graph.arena.buffer_info(), 1)
        else:
            self.lib.bs_mtp_reset(self.engine, *self.graph.arena.buffer_info())
        self.row = _shared(self, ROW_BYTES) if direct else None

    def step(self, position, token, hc, output=None, *, anchors=None):
        raw = self.row
        if raw is None:
            raw = self.gather.token_row(token)
            if len(raw) != ROW_BYTES:
                raise ValueError("Invalid MTP embedding")
        else:
            self.gather.token_row_into(token, memoryview(raw).cast("B"))
        prime = output is None
        result = None if prime else ct.byref(self.output)
        if anchors is None:
            ns = self.lib.bs_mtp_step(self.engine, position, int(prime), raw, hc, result, output)
        else:
            if prime:
                raise ValueError("MTP correction cannot prime the cache")
            verified, predicted = anchors
            ns = self.lib.bs_mtp_corrected(self.engine, position, raw, hc, result, output,
                                           verified, predicted)
        token = None if prime else self.output.value
        if not prime and not valid_token(token):
            raise ValueError("Invalid proposal")
        return token, ns


def _rebuild(draft, inputs, residuals, *, global_norm=False):
    """Predict every successor from a clean cache and true preceding target states."""
    draft.reset(global_norm=global_norm)
    out = HC()
    return [draft.step(i, token, residuals[i], out)[0] for i, token in enumerate(inputs)]


def _rank_replay(draft, replay, states):
    """Replay a causal rollout after timing, querying scores only after prediction."""
    draft.reset()
    inputs = [replay["first_token"], *replay["tokens"][:-1]]
    rows = []
    for block in replay["blocks"]:
        pos = block["cursor"]
        token, residual = inputs[pos], states[pos]
        ranks = []
        for j, expected in enumerate(block["proposals"]):
            out = HC()
            token, _ = draft.step(pos+j, token, residual, out)
            if token != expected:
                raise ValueError("Rank replay changed a draft prediction")
            # Predictions past the first rejection have a different context.
            if j < block["committed"]:
                winner = replay["tokens"][pos+j]
                ranks.append(draft.lib.bs_mtp_rank(draft.engine, pos+j, token, winner))
            residual = out
        rows.append(dict(cursor=pos, ranks=ranks))
        for j in range(1, block["committed"]):
            draft.step(pos+j, inputs[pos+j], states[pos+j])
    return rows


def decode(target, draft, *, arm="mtp", replay=False, capture_states=None):
    """Generate from the seed. Only target winners may extend the committed prefix."""
    if arm in TAIL_LISTS:
        width, variant = 3, TAIL_LISTS[arm]
    elif arm in ("both", "corrected"):
        width, variant = 3, TRIPLE_BOTH
    elif arm == "qkv_global":
        width, variant = 3, TRIPLE_QKV_PLANES
    elif arm in TRIPLES:
        width, variant = 3, TRIPLES[arm]
    elif arm == "quad_both":
        width, variant = 4, QUAD_BOTH
    elif arm in QUADS:
        width, variant = 4, QUADS[arm]
    else:
        width = 4 if arm == "mtp" else WIDTHS[arm]
        variant = VARIANTS[width]
    target.reset(variant)
    shared = (_shared(target, width*FRAME)
              if variant in (*TRIPLES.values(), *TAIL_LISTS.values(), TRIPLE_BOTH, QUAD_BOTH) else None)
    quad = arm == "qkv_quad"
    global_norm = arm == "qkv_global"
    draft.reset(direct=shared is not None, quad=quad, global_norm=global_norm)
    ids, committed = (U*width)(), U()
    history = (HC*width)()
    tentative = (HC*(width-1))()
    begin = perf_counter_ns()
    target.lib.bs_step(target.engine, 1, NO_DRAFT, _frames(target, [SEED], shared), ids, history)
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
        # Only the remaining capacity can select the shorter verifier.
        # Leave speculative state and the current target cursor intact.
        span = min(width, COUNT-pos) if arm in TAIL_LISTS else width
        if span >= 2 and pos + span <= COUNT:
            candidate, residual = token, hc
            # The first input of the previous block always committed. Save
            # its draft estimate before the next proposal overwrites it.
            # history stays live until the subsequent target submission.
            anchors = None
            if arm == "corrected" and pos:
                anchors = history[0], HC.from_buffer_copy(tentative[0])
            for j in range(span-1):
                candidate, ns = draft.step(pos+j, candidate, residual, tentative[j],
                                           anchors=anchors if j == 1 else None)
                proposals.append(candidate)
                predict_ns.append(ns)
                residual = tentative[j]
        after_draft = perf_counter_ns()
        raw = _frames(target, (token, *proposals), shared)
        after_gather = perf_counter_ns()
        proposal_ids = (U*len(proposals))(*proposals) if proposals else None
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
            blocks.append(dict(cursor=pos, proposals=proposals, winners=list(ids[:batch]), committed=n,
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
        if capture_states is not None:
            capture_states.extend(states)
        return dict(result, state_sha256=intel_lookup._state(target), hidden_sha256=digest.hexdigest(),
                    teacher=_rebuild(draft, [first, *emitted[:-1]], states, global_norm=global_norm))
    passes = len(blocks)
    target_calls = target.counts[variant]*passes + target.counts[KV16]*(len(steps)-passes)
    if arm in TAIL_LISTS and len(blocks[-1]["winners"]) == 2:
        target_calls += target.counts[REUSE_PAIR] - target.counts[variant]
    full, prime = FULL-int(quad), PRIME-int(quad)
    draft_calls = sum(full*len(b["predict_ns"]) + prime*len(b["prime_ns"]) for b in blocks)
    return dict(result, arm=arm, warm_ns=warm, step_ns=steps, queue_ns=queue,
                submissions=len(steps), dispatches=target_calls, draft_dispatches=draft_calls,
                tok_s=COUNT*1e9/elapsed)


def matched_widths(target, draft):
    """Measure the opt-in combined lists with matching direct input staging.

    The caller must record both lists first. This does not replace the
    historical four-position crossover, which uses copied input frames.
    """
    if any(target.counts.get(variant) != 1625 for variant in (TRIPLE_BOTH, QUAD_BOTH)):
        raise ValueError("Matched B3/B4 lists are not recorded")
    trials = [decode(target, draft, arm=arm) for arm in MATCHED_ORDER]
    replays = {arm: decode(target, draft, arm=arm, replay=True) for arm in MATCHED_WIDTHS}
    return dict(trials=trials, replays=replays)


def pair_study(target, draft):
    """Exercise the archived pair fallback only with its two original lists."""
    if any(key not in target.counts for key in TAIL_LISTS.values()):
        raise ValueError("Missing archived pair lists")
    trials = [decode(target, draft, arm=arm) for arm in TAIL_ORDER]
    replays = {arm: decode(target, draft, arm=arm, replay=True) for arm in TAIL_ARMS}
    return dict(trials=trials, replays=replays)


def check_prefix(target, greedy):
    """Check both timed and timestamped lists before measuring real speculation."""
    reference = []
    lists = (*TRIPLES.items(), *TRACES.items(), *QUAD_TRACES.items(), ("quad_both", QUAD_BOTH))
    for name, variant in lists:
        width = 4 if variant in (*QUAD_TRACES.values(), QUAD_BOTH) else 3
        ids, keep, states = (U*width)(), U(), (HC*width)()
        tokens = [greedy["first_token"], *greedy["tokens"][:width-1]]
        proposals = (U*(width-1))(*tokens[1:])
        target.reset(variant)
        frames = _shared(target, width*FRAME)
        target.lib.bs_step(target.engine, 1, NO_DRAFT, _frames(target, [SEED], frames), ids, None)
        label = f"{name} list {variant}"
        if ids[0] != tokens[0]:
            raise ValueError(f"B{width} prefix seed changed for {label}")
        target.lib.bs_verify4(target.engine, width, proposals, _frames(target, tokens, frames),
                              ids, states, ct.byref(keep))
        if keep.value != width or list(ids) != greedy["tokens"][:width]:
            raise ValueError(f"B{width} prefix winners for {label} at cursor 0: "
                             f"{list(ids)} vs {greedy['tokens'][:width]}, committed={keep.value}")
        # The sparse delta16 trace supplies the fourth reference row.
        for pos, row in enumerate(states):
            digest = sha256(row).digest()
            if pos == len(reference):
                reference.append(digest)
            elif digest != reference[pos]:
                raise ValueError(f"B{width} prefix hidden state changed for {label} at position {pos}")


def _profile(target, variant, reference):
    """Replay the same real proposal blocks on a separate timestamped list."""
    width = 4 if variant in QUAD_TRACES.values() else 3
    labels = target.labels[variant]
    stamps = (Q*(len(labels)+1))()
    mask = (1 << target.info[4])-1
    target.reset(variant)
    shared = _shared(target, width*FRAME)
    seed = (U*width)()
    target.lib.bs_step(target.engine, 1, NO_DRAFT, _frames(target, [SEED], shared), seed, None)
    first = seed[0]
    if first != reference["first_token"]:
        raise ValueError(f"Changed B{width} profiling seed")
    ids, committed = (U*width)(), U()
    samples = []
    record = (U*intel_reuse.WORDS)()
    start = perf_counter_ns()
    for block in reference["blocks"]:
        pos = block["cursor"]
        if len(target.history) != pos+1:
            raise ValueError(f"Stale B{width} profiling history")
        token = reference["tokens"][pos-1] if pos else first
        proposals = (U*(width-1))(*block["proposals"])
        raw = _frames(target, (token, *proposals), shared)
        duration = target.lib.bs_verify4(target.engine, width, proposals, raw, ids, None, ct.byref(committed))
        if committed.value != block["committed"] or list(ids) != block["winners"]:
            raise ValueError(f"Profiled B{width} winners changed on list {variant} at cursor {pos}: "
                             f"{list(ids)} vs {block['winners']}, "
                             f"committed={committed.value} vs {block['committed']}")
        del target.history[pos+1+committed.value:]
        target.lib.bs_timestamps(target.engine, stamps, len(stamps))
        totals = Counter()
        for i, label in enumerate(labels):
            totals[label] += (stamps[i+1]-stamps[i]) & mask
        samples.append(dict(token=ids[committed.value-1], cursor=pos, winners=list(ids),
                            queue_ns=duration, ticks=dict(totals),
                            begin_tick=stamps[0] & mask, end_tick=stamps[-1] & mask))
        target.lib.bs_routes(target.engine, record, len(record))
        # Retain sparse IDs and descriptors, excluding unused B3 slots.
        slots = width*8
        words = []
        for i in range(0, len(record), 64):
            words.extend(record[i:i+slots])
            words.extend(record[i+32:i+32+slots])
        if variant in (TRACE_BASE3, TRACE_QUAD_DELTA):
            samples[-1]["routes"] = words
        else:
            samples[-1]["route_sha256"] = sha256(struct.pack(f"<{len(words)}I", *words)).hexdigest()
    return dict(first_token=first, dispatches=dict(Counter(labels)), samples=samples,
                start_ns=start, wall_ns=perf_counter_ns()-start)


def run(target, core_path, core, command_type):
    from benchmarks.native_runtime import intel_mtp_graph
    start = perf_counter_ns()
    signed_bytes = target.lib.bs_signed_bytes(target.engine)
    if signed_bytes != SIGNED_BYTES:
        raise ValueError("Unexpected signed U27 allocation")
    graph = intel_mtp_graph.build(core_path)
    info = (Q*5)()
    lib = target.lib
    engine = lib.bs_create(graph.hidden, graph.winners, info)
    try:
        if list(info) != list(target.info):
            raise ValueError("MTP and target device properties differ")
        draft = Draft(lib, engine, graph, target.gather)
        resident = draft.prepare(core, command_type, quad=True)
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
        states = []
        mtp = decode(target, draft, replay=True, capture_states=states)
        depth_trials = [target.measure() if arm == "fp16" else decode(target, draft, arm=arm)
                        for arm in DEPTH_ORDER]
        replays = {arm: decode(target, draft, arm=arm, replay=True) for arm in WIDTHS}
        triple_trials = [decode(target, draft, arm=arm) for arm in TRIPLE_ORDER]
        triple_replays = {arm: decode(target, draft, arm=arm, replay=True) for arm in TRIPLES}
        profiles = {arm: _profile(target, variant, triple_replays["base"])
                    for arm, variant in TRACES.items()}
        # Reset each compact list and replay it again in reverse order.
        # Keep the two observations separate from the throughput trials.
        mirror = {arm: _profile(target, TRACES[arm], triple_replays["base"]) for arm in MIRROR_ORDER}
        begin = perf_counter_ns()
        ranks = {arm: _rank_replay(draft, replays[arm], states) for arm in ("mtp3", "mtp4")}
        ranking = dict(start_ns=begin, elapsed_ns=perf_counter_ns()-begin, rows=ranks)
        # A change to draft normalization can change block boundaries. Keep
        # the target-only profile panel and the original rank study intact.
        norm_trials = [decode(target, draft, arm=arm) for arm in NORM_ORDER]
        norm_replays = {arm: decode(target, draft, arm=arm, replay=True) for arm in NORM_ARMS}
        return dict(method=METHOD, norm_sha256=graph.norm_sha256,
                    norm=dict(trials=norm_trials, replays=norm_replays),
                    profiles=profiles, mirror_profiles=mirror, ranking=ranking,
                    shared_transforms=target.counts[TRIPLE_BASE]-target.counts[TRIPLE_SELECTIVE4],
                    matrix_bytes=target.bytes, signed_bytes=signed_bytes,
                    seed=SEED, backend="level_zero", draft_rows=DRAFT_ROWS,
                    weight_bytes=resident, full=FULL, prime=PRIME, setup_ns=setup,
                    trials=trials, grouped=grouped, mtp=mtp,
                    depth=dict(trials=depth_trials, replays=replays),
                    triple=dict(trials=triple_trials, replays=triple_replays))
    finally:
        lib.bs_destroy(engine)
