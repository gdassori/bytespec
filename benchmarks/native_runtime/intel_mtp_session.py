"""Validate causal MTP evidence against full-vocabulary KV16 greedy decoding."""
from hashlib import sha256
from statistics import median
import struct

from benchmarks.native_runtime import intel_kv, intel_lookup, intel_mtp as mtp, intel_reuse, intel_reuse_session
from benchmarks.native_runtime.decode_session import EMISSIONS, positive, read_result, valid_token
from benchmarks.native_runtime.decode_worker import SEED

FILE = mtp.FILE
_TIMED = intel_kv._FIELDS - {"inputs"}
_REPLAY = {"first_token", "tokens", "blocks", "start_ns", "elapsed_ns",
           "state_sha256", "hidden_sha256", "teacher"}
_PROFILE = {"first_token", "dispatches", "samples", "start_ns", "wall_ns"}
_SAMPLE = {"token", "cursor", "winners", "queue_ns", "ticks", "begin_tick", "end_tick"}


def _check_draft(record, expected, teacher, timed, width=4):
    blocks = record["blocks"]
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Missing MTP proposals")
    passes = len(blocks)
    cursor = predict = prime = gather = 0
    counts = [0] * width
    signature = []
    for i, block in enumerate(blocks):
        ids, drafts = block["winners"], block["proposals"]
        if (set(block) != {"cursor", "proposals", "winners", "committed", "predict_ns",
                           "prime_ns", "draft_wall_ns", "prime_wall_ns", "gather_ns"} or
                not positive(block["gather_ns"]) or
                type(block["cursor"]) is not int or block["cursor"] != cursor or
                cursor+width > EMISSIONS or not isinstance(ids, list) or len(ids) != width or
                not isinstance(drafts, list) or len(drafts) != width-1 or
                not all(map(valid_token, ids+drafts)) or drafts[0] != teacher[cursor]):
            raise ValueError("Invalid MTP proposals or stale prefix")
        n = next((j+1 for j in range(width-1) if ids[j] != drafts[j]), width)
        if (not positive(block["committed"]) or block["committed"] != n or
                ids[:n] != expected[cursor+1:cursor+1+n]):
            raise ValueError("Invalid MTP acceptance")
        for key, count, wall in (("predict_ns", width-1, "draft_wall_ns"),
                                 ("prime_ns", n-1, "prime_wall_ns")):
            durations = block[key]
            if (not isinstance(durations, list) or len(durations) != count or
                    not all(map(positive, durations)) or not positive(block[wall]) or
                    sum(durations) > block[wall]):
                raise ValueError("Invalid MTP queue timing")
        total = block["draft_wall_ns"] + block["prime_wall_ns"] + block["gather_ns"]
        if timed and (i >= len(record["step_ns"]) or i >= len(record["queue_ns"]) or
                      total+record["queue_ns"][i] > record["step_ns"][i]):
            raise ValueError("Overlapping MTP and verification intervals")
        predict += block["draft_wall_ns"]
        prime += block["prime_wall_ns"]
        gather += block["gather_ns"]
        counts[n-1] += 1
        signature.append((cursor, drafts, ids))
        cursor += n
    tail = EMISSIONS-cursor
    if not 0 <= tail < width or predict+prime+gather > record["elapsed_ns"]:
        raise ValueError("Incomplete MTP verification")
    accepted = cursor-passes
    if timed and (not positive(record["draft_dispatches"]) or
                  record["draft_dispatches"] != (width-1)*passes*mtp.FULL + accepted*mtp.PRIME):
        raise ValueError("Incorrect draft dispatch count")
    stats = dict(submissions=passes+tail, proposals=(width-1)*passes, accepted=accepted,
                 serial_steps=tail)
    stats[f"committed_1_to_{width}"] = counts
    times = dict(predict_ns=predict, prime_ns=prime, gather_ns=gather)
    if timed:
        times["verify_queue_ns"] = sum(record["queue_ns"][:passes])
    return stats, signature, times


def _crossover(data, expected, teacher, previous, oracle, *, order, widths, signatures, controls):
    if not isinstance(data, dict) or set(data) != {"trials", "replays"}:
        raise ValueError("Invalid MTP crossover fields")
    trials, replays = data["trials"], data["replays"]
    if (not isinstance(trials, list) or len(trials) != len(order) or
            not isinstance(replays, dict) or set(replays) != set(widths)):
        raise ValueError("Invalid MTP crossover design")
    rates = {arm: [] for arm in order}
    times = {arm: [] for arm in widths}
    signatures, stats = dict(signatures), {}
    for arm, trial in zip(order, trials, strict=True):
        fields = _TIMED if arm == "fp16" else _TIMED | {"blocks", "draft_dispatches"}
        if (not isinstance(trial, dict) or set(trial) != fields or trial["arm"] != arm or
                intel_kv._predictions(trial) != expected):
            raise ValueError("Invalid depth trial order or greedy output")
        count, extra = EMISSIONS, 0
        if arm != "fp16":
            measured, blocks, costs = _check_draft(trial, expected, teacher, True, widths[arm])
            if blocks != signatures.setdefault(arm, blocks):
                raise ValueError("MTP rollout changed between trials")
            stats[arm] = measured
            times[arm].append(costs)
            count, extra = measured["submissions"], 40*len(blocks)
        previous = intel_kv._timing(trial, 1585, previous, submissions=count, extra_dispatches=extra)
        rates[arm].append(trial["tok_s"])
    for arm, width in widths.items():
        replay = replays[arm]
        if (not isinstance(replay, dict) or set(replay) != _REPLAY or
                not positive(replay["start_ns"]) or replay["start_ns"] < previous or
                not positive(replay["elapsed_ns"]) or intel_kv._predictions(replay) != expected or
                not intel_kv._tokens(replay["teacher"]) or replay["teacher"] != teacher or
                any(replay[k] != oracle[k] for k in ("hidden_sha256", "state_sha256"))):
            raise ValueError("MTP depth replay changed state or one-step teacher")
        measured, blocks, _ = _check_draft(replay, expected, teacher, False, width)
        if blocks != signatures[arm] or measured != stats[arm]:
            raise ValueError("MTP depth replay changed proposals")
        previous = replay["start_ns"] + replay["elapsed_ns"]
    medians = {arm: median(samples) for arm, samples in rates.items()}
    result = dict(tok_s=rates, median_tok_s=medians, stats=stats, times=times)
    for name, control in controls.items():
        result["speedup_vs_"+name] = {arm: rate/medians[control] for arm, rate in medians.items()}
    return result, previous, signatures


def _compact_digest(routes, slots):
    """Rebuild the device record from validated sparse descriptors."""
    words = []
    for i in range(0, len(routes), 2*slots):
        ids, descriptors = routes[i:i+slots], routes[i+slots:i+2*slots]
        words.extend(ids)
        live = [v for v in descriptors if v]
        words.extend(live + [0]*(slots-len(live)))
    return sha256(struct.pack(f"<{len(words)}I", *words)).hexdigest()


def _profiles(output, report, data, previous, replay_stats, *, width):
    # Reproduce every prediction, including discarded winners after rejection.
    base, checksum = read_result(output / intel_reuse_session.FILE)
    if width == 4:
        variants, sparse = mtp.QUAD_TRACES, "delta16"
        traces = data["quad_profiles"]
        reference = data["matched"]["replays"]["quad_both"]
    else:
        variants, sparse = mtp.TRACES, "base"
        traces = data["profiles"]
        reference = data["triple"]["replays"]["base"]
    if (checksum != report["reuse4"]["sha256"] or not isinstance(traces, dict) or
            set(traces) != set(variants)):
        raise ValueError(f"Changed B{width} profile controls")
    calls = base["replays"]["both"]["dispatches"]
    blocks = reference["blocks"]
    control = dict(first_token=reference["first_token"],
                   tokens=[b["winners"][b["committed"]-1] for b in blocks])
    stages, clocks = {}, {}
    for arm in variants:
        trace = traces[arm]
        fields = _SAMPLE | ({"routes"} if arm == sparse else {"route_sha256"})
        if (not isinstance(trace, dict) or set(trace) != _PROFILE or
                not positive(trace["start_ns"]) or trace["start_ns"] < previous or
                trace["dispatches"] != calls or not isinstance(trace["samples"], list) or
                any(not isinstance(s, dict) or set(s) != fields for s in trace["samples"])):
            raise ValueError(f"Invalid B{width} profile order or dispatches")
        stage, clock, wall = replay_stats({arm: trace}, control, {arm: 1625},
                                          report["frequency_hz"], report["timestamp_bits"], len(blocks))
        for sample, block in zip(trace["samples"], blocks, strict=True):
            if (type(sample["cursor"]) is not int or sample["cursor"] != block["cursor"] or
                    sample["winners"] != block["winners"] or not all(map(valid_token, sample["winners"]))):
                raise ValueError(f"Changed B{width} profile winners or cursor")
        previous = trace["start_ns"] + wall
        stages.update(stage)
        clocks.update(clock)
    routes = [sample["routes"] for sample in traces[sparse]["samples"]]
    weights = intel_reuse.active_weights(routes, base["tiers"], len(blocks), data["matrix_bytes"], batch=width)
    if weights["dense_bytes_per_block"] != 1_524_453_376:
        raise ValueError("Unexpected dense matrix footprint")
    digests = [_compact_digest(reference, width*8) for reference in routes]
    for arm in variants:
        if arm == sparse:
            continue
        for sample, digest in zip(traces[arm]["samples"], digests, strict=True):
            if sample["route_sha256"] != digest:
                raise ValueError(f"Changed expert routes for {arm} at cursor {sample['cursor']}")
    counts = weights["routes"]
    groups = dict(direct=counts["assignments"]*2560, compact=counts["assignments"]*1280,
                  live_rows=counts["unique"]*2560)
    if width == 3:
        # Twelve compact ranks per layer. Pairing halves the X grid of its
        # respective expert kernel. Block reads only affect dense projections.
        ranks = counts["assignments"] // 2
        groups.update(down2=ranks*(512 + 1024), gu2=ranks*(256 + 2048),
                      block=groups["compact"], experts2=ranks*(256 + 1024),
                      fused3=ranks*(256 + 1024))
    result = dict(median_stage_ns=stages, replay_clocks=clocks, active_weights=weights,
                  expert_workgroups=groups)
    if width == 3:
        result["signed_bytes"] = data["signed_bytes"]
    return result, previous


def _memory(trials, expected, teacher, previous, signature):
    """Only the gather destination changes between these two baseline arms."""
    if not isinstance(trials, list) or len(trials) != len(mtp.MEMORY_ORDER):
        raise ValueError("Invalid memory comparison")
    rates, costs = {"mtp3": [], "base": []}, {"mtp3": [], "base": []}
    for arm, trial in zip(mtp.MEMORY_ORDER, trials, strict=True):
        if (set(trial) != _TIMED | {"blocks", "draft_dispatches"} or trial["arm"] != arm or
                intel_kv._predictions(trial) != expected):
            raise ValueError("Changed input staging trial")
        stats, blocks, times = _check_draft(trial, expected, teacher, True, 3)
        if blocks != signature:
            raise ValueError("Input staging changed proposals")
        previous = intel_kv._timing(trial, 1585, previous, submissions=stats["submissions"],
                                    extra_dispatches=40*len(blocks))
        rates[arm].append(trial["tok_s"])
        costs[arm].append(times["gather_ns"])
    medians = {arm: median(samples) for arm, samples in rates.items()}
    return dict(tok_s=rates, median_tok_s=medians, gather_ns=costs,
                shared_vs_buffered=medians["base"]/medians["mtp3"]), previous


def _rank_summary(ranking, replays, previous):
    """Count only reachable proposals, including the first mismatch of each block."""
    widths = {"mtp3": 3, "mtp4": 4}
    if (not isinstance(ranking, dict) or set(ranking) != {"start_ns", "elapsed_ns", "rows"} or
            not positive(ranking["start_ns"]) or ranking["start_ns"] < previous or
            not positive(ranking["elapsed_ns"]) or not isinstance(ranking["rows"], dict) or
            set(ranking["rows"]) != set(widths)):
        raise ValueError("Invalid untimed MTP rank replay")
    known = set(replays["mtp4"]["teacher"])
    for arm in widths:
        for block in replays[arm]["blocks"]:
            known.update(block["proposals"])
    membership = dict.fromkeys(known, True)
    shared, result = {}, {}
    for arm, width in widths.items():
        rows, blocks = ranking["rows"][arm], replays[arm]["blocks"]
        if not isinstance(rows, list) or len(rows) != len(blocks):
            raise ValueError("Missing rank replay blocks")
        counts = [dict(eligible=0, top1=0, top2=0, top4=0, top8=0, outside=0)
                  for _ in range(width-1)]
        for row, block in zip(rows, blocks, strict=True):
            pos = block["cursor"]
            if (not isinstance(row, dict) or set(row) != {"cursor", "ranks"} or
                    type(row["cursor"]) is not int or row["cursor"] != pos or
                    not isinstance(row["ranks"], list) or
                    len(row["ranks"]) != min(block["committed"], width-1)):
                raise ValueError("Unreachable or missing MTP proposal rank")
            for j, rank in enumerate(row["ranks"]):
                winner, proposal = block["winners"][j], block["proposals"][j]
                if (type(rank) is not int or not 0 <= rank <= mtp.DRAFT_ROWS or
                        (rank == 1) != (winner == proposal) or
                        membership.setdefault(winner, rank > 0) != (rank > 0)):
                    raise ValueError("Inconsistent MTP shortlist rank")
                # At matching cursors the draft caches were repaired from the
                # same committed prefix, regardless of target batch width.
                entry = proposal, winner, rank
                if shared.setdefault((pos, j), entry) != entry:
                    raise ValueError("MTP rank changed across matching prefixes")
                count = counts[j]
                count["eligible"] += 1
                count["outside"] += rank == 0
                for k in (1, 2, 4, 8):
                    count[f"top{k}"] += 0 < rank <= k
        result[arm] = counts
    return result, ranking["start_ns"] + ranking["elapsed_ns"]


def validate(output, report, replay_stats):
    data, digest = read_result(output / FILE)
    control, checksum = read_result(output / intel_lookup.FILE)
    if (checksum != report["lookup4"]["sha256"] or data["method"] != mtp.METHOD or
            type(data["seed"]) is not int or data["seed"] != SEED or data["backend"] != "level_zero" or
            not positive(data["setup_ns"]) or any(not positive(data[k]) or data[k] != v for k, v in
                (("weight_bytes", mtp.PACKED_BYTES), ("signed_bytes", mtp.SIGNED_BYTES),
                 ("draft_rows", mtp.DRAFT_ROWS), ("full", mtp.FULL),
                 ("prime", mtp.PRIME))) or not isinstance(data["trials"], list) or
            len(data["trials"]) != len(mtp.ORDER) or not intel_kv._tokens(data["mtp"]["teacher"])):
        raise ValueError("Invalid MTP method, geometry or control")
    expected = intel_kv._predictions(control["lookup"])
    teacher = data["mtp"]["teacher"]
    previous = control["forced"]["start_ns"] + control["forced"]["elapsed_ns"] + data["setup_ns"]
    rates = {a: [] for a in mtp.ARMS}
    times = []
    stats, signature, _ = _check_draft(data["mtp"], expected, teacher, False)
    for arm, trial in zip(mtp.ORDER, data["trials"], strict=True):
        fields = _TIMED if arm == "fp16" else _TIMED | {"blocks"}
        if arm == "mtp":
            fields = fields | {"draft_dispatches"}
        if (set(trial) != fields or trial["arm"] != arm or
                intel_kv._predictions(trial) != expected):
            raise ValueError("Invalid trial schedule or changed greedy sequence")
        count, extra = EMISSIONS, 0
        if arm == "mtp":
            measured, blocks, costs = _check_draft(trial, expected, teacher, True)
            if measured != stats or blocks != signature:
                raise ValueError("MTP predictions changed between trials")
            times.append(costs)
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
    depth, previous, signatures = _crossover(
        data["depth"], expected, teacher, previous, report["oracle4"], order=mtp.DEPTH_ORDER,
        widths=mtp.WIDTHS, signatures={"mtp4": signature}, controls={"serial": "fp16", "quad": "mtp4"})
    delta4, previous, _ = _crossover(
        data["delta4"], expected, teacher, previous, report["oracle4"], order=mtp.QUAD_ORDER,
        widths=dict.fromkeys(mtp.QUADS, 4), signatures=dict.fromkeys(mtp.QUADS, signature),
        controls={"op9": "op9"})
    # Every factor must reproduce even speculative, subsequently rejected winners.
    triple, previous, _ = _crossover(
        data["triple"], expected, teacher, previous, report["oracle4"], order=mtp.TRIPLE_ORDER,
        widths=dict.fromkeys(mtp.TRIPLES, 3), signatures=dict.fromkeys(mtp.TRIPLES, signatures["mtp3"]),
        controls={"base": "base", "both": "both"})
    # The new drafter may change the rollout, never the greedy continuation.
    # Anchor-free block zero and every first prediction remain pinned.
    correction, previous, compared = _crossover(
        data["correction"], expected, teacher, previous, report["oracle4"],
        order=mtp.CORRECTION_ORDER, widths={"both": 3, "corrected": 3},
        signatures={"both": signatures["mtp3"]}, controls={"both": "both"})
    if compared["corrected"][0] != compared["both"][0]:
        raise ValueError("MTP correction changed the initial block")
    memory, previous = _memory(data["memory_trials"], expected, teacher, previous, signatures["mtp3"])
    # Match each width to its own control, including all rejected winners.
    matched, previous, _ = _crossover(
        data["matched"], expected, teacher, previous, report["oracle4"], order=mtp.MATCHED_ORDER,
        widths=mtp.MATCHED_WIDTHS, signatures={"both": signatures["mtp3"], "quad_both": signature},
        controls={"both": "both"})
    matched["quad_profiles"], previous = _profiles(output, report, data, previous, replay_stats, width=4)
    triple["profiles"], previous = _profiles(output, report, data, previous, replay_stats, width=3)
    ranks, previous = _rank_summary(data.get("ranking"), data["depth"]["replays"], previous)
    if previous > report["worker_start_ns"] + report["worker_wall_ns"]:
        raise ValueError("MTP replay exceeds worker lifetime")
    medians = {arm: median(samples) for arm, samples in rates.items()}
    return dict(method=mtp.METHOD, sha256=digest, tok_s=rates, median_tok_s=medians,
                speedup={arm: rate/medians["fp16"] for arm, rate in medians.items()},
                teacher_matches=sum(a == b for a, b in zip(teacher, expected[1:], strict=True)),
                mtp=stats, times=times, depth=depth, delta4=delta4, triple=triple, memory=memory,
                proposal_ranks=ranks, correction=correction, matched=matched)
