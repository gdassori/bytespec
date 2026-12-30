"""Account for a complete set of matched, single-token T-Qwen4 passes."""
from collections import Counter
from statistics import median
import re


def number(x, low=0):
    if type(x) is not int or not low <= x < 2**63:
        raise ValueError("Missing or invalid integer counter")
    return x


def category(op, fmt, name):
    """Keep unrecognized work explicit. Formats alone cannot identify shared vs routed work."""
    name, fmt = name.lower(), fmt.upper()
    if op == "MUL_MAT_ID":
        return "routed " + fmt
    if op == "GET_ROWS" and "per_layer_token_embd" in name:
        return "engram lookup"
    if op == "MUL_MAT":
        if name.startswith("output") and "norm" not in name:
            return "output " + fmt
        if "shexp" in name or "shared" in name:
            return "shared expert " + fmt
        if "ffn_gate_inp" in name or "router" in name:
            return "router " + fmt
        if "attn" in name or "ssm" in name:
            return "attention projections " + fmt
        return "other matrix " + fmt
    return op


def summarize(raw):
    passes = raw["passes"]
    number(raw["load_ns"], 1)
    if (number(raw["mapped_shards"]) != 2 or not 1 <= number(raw["prompt_tokens"]) <= 128
            or not isinstance(passes, list) or len(passes) != 5):
        raise ValueError("Incomplete profile")
    reference = None
    totals, active, slots = Counter(), Counter(), Counter()
    durations, io, rankings = [], [], []
    for sample, tracing in zip(passes, (False, False, True, True, False)):
        tokens = sample["tokens"]
        number(sample["prefill_ns"], 1)
        if sample["trace"] is not tracing or not isinstance(tokens, list) or not 8 <= len(tokens) <= 16:
            raise ValueError("Wrong trace order or short decode")
        sequence, times, per_pass = [], [], Counter()
        for token in tokens:
            inp, out = number(token["input"]), number(token["next"])
            digest = token["logit_id"]
            if (not isinstance(digest, str) or not re.fullmatch("[0-9]{1,20}", digest)
                    or (sequence and inp != sequence[-1][1])):
                raise ValueError("Invalid greedy sequence or logits fingerprint")
            sequence.append((inp, out, digest))
            decode, greedy = number(token["decode_ns"], 1), number(token["greedy_ns"], 1)
            times.append(decode + greedy)
            ops = token["ops"]
            if not isinstance(ops, list) or bool(ops) != tracing:
                raise ValueError("Missing or unexpected CPU trace")
            if not tracing:
                continue
            seen, accounted = set(), 0
            for op, fmt, name, ns, calls, hit, count in ops:
                key = (op, fmt, name)
                if (not all(isinstance(k, str) for k in key) or not op or not fmt or key in seen
                        or number(hit) > number(count) or (count and op != "MUL_MAT_ID")):
                    raise ValueError("Invalid operation entry")
                seen.add(key)
                number(calls, 1)
                accounted += number(ns)
                group = category(*key)
                per_pass[group] += ns
                if op == "MUL_MAT_ID":
                    active[group] += hit
                    slots[group] += count
            if accounted > decode or not accounted:
                raise ValueError("Operator time outside decode interval")
            per_pass["dispatch and untraced decode"] += decode - accounted
            per_pass["greedy selection"] += greedy
        if tracing:
            rankings.append(per_pass)
            totals.update(per_pass)
        if reference is None:
            reference = sequence
        if reference != sequence:
            raise ValueError("Greedy replay or logits fingerprint mismatch")
        durations.append(sum(times))
        io.append({k: sum(number(t[k]) for t in tokens) for k in ("majflt", "minflt", "read_bytes")})

    count = 2 * len(reference)
    plain = durations[1] + durations[4]
    timed = durations[2] + durations[3]
    if sum(totals.values()) != timed:
        raise ValueError("Timing reconciliation failed")
    return dict(tokens_per_pass=len(reference), measured_tokens_per_mode=count,
                mean_plain_ms=plain / count / 1e6, mean_traced_ms=timed / count / 1e6,
                plain_tokens_s=count * 1e9 / plain, trace_over_plain=timed / plain,
                median_plain_ms=median(t["decode_ns"] + t["greedy_ns"]
                                       for i in (1, 4) for t in passes[i]["tokens"]) / 1e6,
                pass_ns=durations, pass_io=io, active_products=dict(active), product_slots=dict(slots),
                by_time=[dict(group=k, total_ns=v, mean_ms=v / count / 1e6, percent=100 * v / timed,
                              pass_ms=[p[k] / len(reference) / 1e6 for p in rankings])
                         for k, v in totals.most_common()])



def compare_u27(raw):
    """Validate one warm-up and two ABBA groups, sharing one stock reference."""
    passes = raw["passes"]
    if not isinstance(passes, list) or len(passes) != 9:
        raise ValueError("Incomplete U27 comparison")
    stock = summarize(dict(raw, passes=[passes[i] for i in (0, 1, 5, 8, 4)]))
    cached = summarize(dict(raw, passes=[passes[i] for i in (0, 2, 6, 7, 3)]))
    rows = number(passes[0]["stock_rows"], 1)
    state = None
    for i, sample in enumerate(passes):
        on = i in (2, 3, 6, 7)
        hits, misses = number(sample["cached_rows"]), number(sample["stock_rows"])
        if (sample["cached"] is not on or bool(hits) != on or hits + misses != rows
                or number(sample["positions"]) != raw["prompt_tokens"] + len(sample["tokens"])):
            raise ValueError("Unexpected U27 order, coverage or logits count")
        counters = tuple(number(sample[k]) for k in ("matrices", "cache_bytes", "setup_ns"))
        if i == 2:
            state = counters
            if not all(state) or state[1] > 3 * 1024**3:
                raise ValueError("Invalid U27 allocation")
        if counters != (state or (0, 0, 0)) or (on and hits != passes[2]["cached_rows"]):
            raise ValueError("Inconsistent U27 cache")

    for result, indices in ((stock, (5, 8)), (cached, (6, 7))):
        times = Counter()
        for i in indices:
            for token in passes[i]["tokens"]:
                before = times.total()
                for op, fmt, name, ns, *_ in token["ops"]:
                    if op == "MUL_MAT" and fmt.upper() == "U27_1":
                        times[name] += ns
                if times.total() == before:
                    raise ValueError("Missing U27 matrix time")
        count = result["measured_tokens_per_mode"]
        result["u27_mean_ms"] = times.total() / count / 1e6
        result["u27_by_name_ms"] = {k: v / count / 1e6 for k, v in times.most_common()}
    if stock["u27_by_name_ms"].keys() != cached["u27_by_name_ms"].keys():
        raise ValueError("Different U27 projections")
    return dict(stock=stock, cached=cached, speedup=stock["mean_plain_ms"] / cached["mean_plain_ms"],
                pair_speedups=[stock["pass_ns"][i] / cached["pass_ns"][i] for i in (1, 4)],
                matrices=state[0], cache_bytes=state[1], setup_ns=state[2],
                cached_rows=passes[2]["cached_rows"], total_rows=rows)
