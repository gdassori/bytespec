"""Exact greedy decoding with three causal suffix proposals and one target pass."""
import ctypes as ct
from hashlib import sha256
from statistics import median
from time import perf_counter_ns

from benchmarks.native_runtime import intel_kv, intel_reuse_session
from benchmarks.native_runtime.decode_session import positive, read_result, valid_token
from benchmarks.native_runtime.decode_worker import COUNT, SEED, VOCAB
from benchmarks.native_runtime.intel_schedule import ORACLE4, REUSE_BOTH

FILE = "lookup4.json"
METHOD = "greedy_suffix_2_8_fp16"
ORDER = ("fp16", "lookup", "lookup", "fp16") * 2
_U = ct.c_uint32
_HIDDEN = 8192


def propose(prefix):
    """Use the longest previous suffix match, preferring the newest occurrence."""
    end = len(prefix)
    for size in range(min(8, end - 3), 1, -1):
        key = prefix[-size:]
        for at in range(end - 3, size - 1, -1):
            if prefix[at-size:at] == key:
                return prefix[at:at+3]
    return []


def _inject(reference, cursor, block):
    # A separate correctness replay forces every commit length. The timed
    # proposer never receives the reference or the next greedy ID.
    drafts = reference[cursor+1:cursor+4]
    reject = block % 4
    if reject < 3:
        drafts[reject] = (drafts[reject] + 1) % VOCAB
    return drafts


def _state(target):
    result = sha256()
    for offset, size in target.graph.state_spans:
        ptr = target.lib.bs_state(target.engine, offset, size)
        result.update((ct.c_ubyte * (4 * size)).from_address(ptr))
    return result.hexdigest()


def decode(target, *, inject=None, replay=False, grouped=False):
    if inject is not None and not replay:
        raise ValueError("Forced rejection is restricted to the correctness replay")
    variant = REUSE_BOTH if grouped else ORACLE4
    target.reset(variant)
    ids, committed = (_U * 4)(), _U()
    hidden = (ct.c_float * (4 * _HIDDEN))() if replay else None
    digest = sha256()
    begin = perf_counter_ns()
    first, _ = target.step(SEED)
    warm = perf_counter_ns() - begin
    prefix, records, steps, queue = [first], [], [], []
    block = 0
    start = perf_counter_ns()
    while len(prefix) <= COUNT:
        before = perf_counter_ns()
        cursor = len(prefix) - 1
        drafts = []
        if COUNT - cursor >= 4:
            drafts = propose(prefix) if inject is None else _inject(inject, cursor, block)
        batch = 1 + len(drafts)
        raw = b"".join(target.frame(x) for x in (prefix[-1], *drafts))
        proposal = (_U * 3)(*drafts) if drafts else None
        duration = target.lib.bs_verify4(target.engine, batch, proposal, raw, ids, hidden,
                                         ct.byref(committed))
        n = committed.value
        if not 1 <= n <= batch:
            raise ValueError("Invalid GPU commit count")
        # Keep only consumed inputs. The last committed winner is the
        # known token for the next call, not part of the gathered history.
        del target.history[cursor+1+n:]
        prefix.extend(ids[:n])
        if drafts:
            records.append(dict(cursor=cursor, proposals=drafts, winners=ids[:4], committed=n))
            block += 1
        if replay:
            digest.update(memoryview(hidden).cast("B")[:n*_HIDDEN*4])
        queue.append(duration)
        steps.append(perf_counter_ns() - before)
    elapsed = perf_counter_ns() - start
    result = dict(first_token=first, tokens=prefix[1:], blocks=records)
    if replay:
        return dict(result, start_ns=start, elapsed_ns=elapsed, hidden_sha256=digest.hexdigest(),
                    state_sha256=_state(target))
    extra = block * (target.counts[variant] - target.counts[ORACLE4])
    return dict(result, arm="grouped" if grouped else "lookup", warm_ns=warm, start_ns=start, elapsed_ns=elapsed,
                step_ns=steps, queue_ns=queue, submissions=len(steps),
                dispatches=len(steps)*target.counts[ORACLE4]+extra, tok_s=COUNT*1e9/elapsed)


def run(target, greedy):
    trials = [target.measure() if arm == "fp16" else decode(target) for arm in ORDER]
    lookup = decode(target, replay=True)
    forced = decode(target, replay=True, inject=intel_kv._predictions(greedy))
    return dict(method=METHOD, seed=SEED, trials=trials, lookup=lookup, forced=forced)


def _check_blocks(records, expected, forced):
    if not isinstance(records, list):
        raise ValueError("Missing proposal evidence")
    cursor = index = 0
    accepted = [0] * 4
    while cursor + 4 <= COUNT:
        drafts = (_inject(expected, cursor, index) if forced
                  else propose(expected[:cursor+1]))
        if not drafts:
            cursor += 1
            continue
        if index >= len(records):
            raise ValueError("Missing verification block")
        record = records[index]
        winners = record["winners"]
        if (set(record) != {"cursor", "proposals", "winners", "committed"} or
                type(record["cursor"]) is not int or record["cursor"] != cursor or
                record["proposals"] != drafts or not all(map(valid_token, record["proposals"])) or
                not isinstance(winners, list) or len(winners) != 4 or not all(map(valid_token, winners))):
            raise ValueError("Invalid proposal or winner evidence")
        n = next((i+1 for i, v in enumerate(drafts) if v != winners[i]), 4)
        if (not positive(record["committed"]) or record["committed"] != n or
                winners[:n] != expected[cursor+1:cursor+1+n] or (forced and n != index % 4 + 1)):
            raise ValueError("Invalid verification prefix")
        cursor += n
        index += 1
        accepted[n-1] += 1
    if index != len(records) or (forced and not all(accepted)):
        raise ValueError("Unexpected verification schedule")
    saved = sum(i * n for i, n in enumerate(accepted))
    return dict(committed_1_to_4=accepted, proposals=3*index, accepted=saved,
                submissions=COUNT-saved, serial_steps=COUNT-saved-index)


def validate(output, report):
    data, digest = read_result(output / FILE)
    controls, checksum = read_result(output / "kv-greedy.json")
    reuse, previous_hash = read_result(output / intel_reuse_session.FILE)
    if (checksum != report["kv_greedy"]["sha256"] or previous_hash != report["reuse4"]["sha256"]
            or data["method"] != METHOD or type(data["seed"]) is not int or data["seed"] != SEED
            or not isinstance(data["trials"], list) or len(data["trials"]) != len(ORDER)):
        raise ValueError("Invalid lookup experiment or changed control")
    expected = intel_kv._predictions(controls[0])
    previous = max(r["start_ns"]+r["wall_ns"] for r in reuse["replays"].values())
    rates = {arm: [] for arm in ORDER}
    stats = None
    for trial, arm in zip(data["trials"], ORDER, strict=True):
        fields = intel_kv._FIELDS - {"inputs"}
        if arm == "lookup":
            fields = fields | {"blocks"}
        if set(trial) != fields or trial["arm"] != arm or intel_kv._predictions(trial) != expected:
            raise ValueError("Lookup order or greedy prediction mismatch")
        count = COUNT
        if arm == "lookup":
            stats = _check_blocks(trial["blocks"], expected, False)
            count = stats["submissions"]
        previous = intel_kv._timing(trial, 1585, previous, submissions=count)
        rates[arm].append(trial["tok_s"])
    for name in ("lookup", "forced"):
        replay = data[name]
        if (not positive(replay["start_ns"]) or replay["start_ns"] < previous or
                not positive(replay["elapsed_ns"]) or intel_kv._predictions(replay) != expected or
                any(replay[k] != report["oracle4"][k] for k in ("hidden_sha256", "state_sha256"))):
            raise ValueError("Rollback replay diverged from serial KV16")
        audit = _check_blocks(replay["blocks"], expected, name == "forced")
        previous = replay["start_ns"] + replay["elapsed_ns"]
    if previous > report["worker_start_ns"] + report["worker_wall_ns"]:
        raise ValueError("Rollback replay exceeds worker lifetime")
    medians = {arm: median(v) for arm, v in rates.items()}
    return dict(method=METHOD, sha256=digest, tok_s=rates, median_tok_s=medians,
                speedup=medians["lookup"]/medians["fp16"], lookup=stats, forced=audit)
