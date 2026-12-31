"""Validate causal MTP evidence against full-vocabulary KV16 greedy decoding."""
from statistics import median

from benchmarks.native_runtime import intel_kv, intel_lookup, intel_mtp as mtp
from benchmarks.native_runtime.decode_session import EMISSIONS, positive, read_result, valid_token
from benchmarks.native_runtime.decode_worker import SEED

FILE = mtp.FILE
_TIMED = intel_kv._FIELDS - {"inputs"}


def _check_draft(record, expected, teacher, timed):
    blocks = record["blocks"]
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Missing MTP proposals")
    quads = len(blocks)
    cursor = predict = prime = 0
    counts = [0] * 4
    signature = []
    for i, block in enumerate(blocks):
        ids, drafts = block["winners"], block["proposals"]
        if (set(block) != {"cursor", "proposals", "winners", "committed", "predict_ns",
                           "prime_ns", "draft_wall_ns", "prime_wall_ns"} or
                type(block["cursor"]) is not int or block["cursor"] != cursor or
                cursor+4 > EMISSIONS or not isinstance(ids, list) or len(ids) != 4 or
                not isinstance(drafts, list) or len(drafts) != 3 or
                not all(map(valid_token, ids+drafts)) or drafts[0] != teacher[cursor]):
            raise ValueError("Invalid MTP proposals or stale prefix")
        n = next((j+1 for j in range(3) if ids[j] != drafts[j]), 4)
        if (not positive(block["committed"]) or block["committed"] != n or
                ids[:n] != expected[cursor+1:cursor+1+n]):
            raise ValueError("Invalid MTP acceptance")
        for key, count, wall in (("predict_ns", 3, "draft_wall_ns"), ("prime_ns", n-1, "prime_wall_ns")):
            durations = block[key]
            if (not isinstance(durations, list) or len(durations) != count or
                    not all(map(positive, durations)) or not positive(block[wall]) or
                    sum(durations) > block[wall]):
                raise ValueError("Invalid MTP queue timing")
        total = block["draft_wall_ns"] + block["prime_wall_ns"]
        if timed and (i >= len(record["step_ns"]) or i >= len(record["queue_ns"]) or
                      total+record["queue_ns"][i] > record["step_ns"][i]):
            raise ValueError("Overlapping MTP and verification intervals")
        predict += block["draft_wall_ns"]
        prime += block["prime_wall_ns"]
        counts[n-1] += 1
        signature.append((cursor, drafts, ids))
        cursor += n
    tail = EMISSIONS-cursor
    if not 0 <= tail < 4 or predict+prime > record["elapsed_ns"]:
        raise ValueError("Incomplete MTP verification")
    accepted = cursor-quads
    if timed and (not positive(record["draft_dispatches"]) or
                  record["draft_dispatches"] != 3*quads*mtp.FULL + accepted*mtp.PRIME):
        raise ValueError("Incorrect draft dispatch count")
    return dict(submissions=quads+tail, proposals=3*quads, accepted=accepted,
                serial_steps=tail, committed_1_to_4=counts), signature, predict, prime


def validate(output, report):
    data, digest = read_result(output / FILE)
    control, checksum = read_result(output / intel_lookup.FILE)
    if (checksum != report["lookup4"]["sha256"] or data["method"] != mtp.METHOD or
            type(data["seed"]) is not int or data["seed"] != SEED or data["backend"] != "level_zero" or
            not positive(data["setup_ns"]) or any(not positive(data[k]) or data[k] != v for k, v in
                (("weight_bytes", mtp.PACKED_BYTES), ("draft_rows", 40960), ("full", mtp.FULL),
                 ("prime", mtp.PRIME))) or not isinstance(data["trials"], list) or
            len(data["trials"]) != len(mtp.ORDER) or not intel_kv._tokens(data["mtp"]["teacher"])):
        raise ValueError("Invalid MTP method, geometry or control")
    expected = intel_kv._predictions(control["lookup"])
    teacher = data["mtp"]["teacher"]
    previous = control["forced"]["start_ns"] + control["forced"]["elapsed_ns"] + data["setup_ns"]
    rates = {a: [] for a in mtp.ARMS}
    times = []
    stats, signature, _, _ = _check_draft(data["mtp"], expected, teacher, False)
    for arm, trial in zip(mtp.ORDER, data["trials"], strict=True):
        fields = _TIMED if arm == "fp16" else _TIMED | {"blocks"}
        if arm == "mtp":
            fields = fields | {"draft_dispatches"}
        if (set(trial) != fields or trial["arm"] != arm or
                intel_kv._predictions(trial) != expected):
            raise ValueError("Invalid trial schedule or changed greedy sequence")
        count, extra = EMISSIONS, 0
        if arm == "mtp":
            measured, blocks, predict, prime = _check_draft(trial, expected, teacher, True)
            if measured != stats or blocks != signature:
                raise ValueError("MTP predictions changed between trials")
            times.append(dict(predict_ns=predict, prime_ns=prime,
                              verify_queue_ns=sum(trial["queue_ns"][:len(blocks)])))
            count, extra = stats["submissions"], 40*len(blocks)
        elif arm != "fp16":
            lookup = intel_lookup._check_blocks(trial["blocks"], expected, False)
            if lookup != report["lookup4"]["lookup"]:
                raise ValueError("Lookup coverage changed")
            count = lookup["submissions"]
            if arm == "grouped":
                extra = 40*len(trial["blocks"])
        previous = intel_kv._timing(trial, 1585, previous, submissions=count, extra_dispatches=extra)
        rates[arm].append(trial["tok_s"])
    for arm in ("grouped", "mtp"):
        replay = data[arm]
        if (not positive(replay["start_ns"]) or replay["start_ns"] < previous or
                not positive(replay["elapsed_ns"]) or intel_kv._predictions(replay) != expected or
                any(replay[k] != report["oracle4"][k] for k in ("hidden_sha256", "state_sha256"))):
            raise ValueError("Grouped replay diverged from serial KV16")
        if arm == "grouped":
            intel_lookup._check_blocks(replay["blocks"], expected, False)
        previous = replay["start_ns"] + replay["elapsed_ns"]
    if previous > report["worker_start_ns"] + report["worker_wall_ns"]:
        raise ValueError("MTP replay exceeds worker lifetime")
    medians = {arm: median(samples) for arm, samples in rates.items()}
    return dict(method=mtp.METHOD, sha256=digest, tok_s=rates, median_tok_s=medians,
                speedup={arm: rate/medians["fp16"] for arm, rate in medians.items()},
                teacher_matches=sum(a == b for a, b in zip(teacher, expected[1:], strict=True)),
                mtp=stats, times=times)
