"""Validate the KV16 crossed benchmark, full-prefix replays and isolated controls."""
from statistics import median

from benchmarks.native_runtime import intel_kv
from benchmarks.native_runtime.decode_session import EMISSIONS, positive, read_result
from benchmarks.native_runtime.intel_factor import ARMS, ORDER, WORKSETS

FILES = ("factors.json", "stages.json", "controls.json", "traffic.json")
CHANGES = dict(current=0, shared=120, mixer=81, both=201)
LAYOUTS = ("tuned_distinct", "tuned_repeated", "original_distinct", "original_repeated")


def _samples(items, count):
    return isinstance(items, list) and len(items) == count and all(map(positive, items))


def controls(data, count):
    order = [ARMS.index(a) for a in ORDER]
    timings = data["launch_ns"]
    if (type(data["launches"]) is not int or data["launches"] != count or
            not _samples(timings, 11) or data["order"] != order or
            not all(type(x) is int for x in data["order"]) or set(data["worksets"]) != set(WORKSETS)):
        raise ValueError("Incomplete dispatch controls")
    result, seen = {}, set()
    budget = sum(timings)
    for key, (_, width, rows, matrices) in WORKSETS.items():
        entry = data["worksets"][key]
        values, ids = entry["samples_ns"], entry["indices"]
        if (not _samples(values, len(order)) or type(entry["equal"]) is not bool or
                not isinstance(ids, list) or len(ids) != matrices or
                any(type(i) is not int or not 0 <= i < 1024 for i in ids) or
                len(set(ids)) != matrices or seen.intersection(ids)):
            raise ValueError("Invalid isolated weight experiment")
        seen.update(ids)
        budget += sum(values)
        # Each trial is one synchronous list spanning all matrices of this shape.
        times = {layout: median(t for t, arm in zip(values, order) if arm == i) / matrices
                 for i, layout in enumerate(LAYOUTS)}
        result[key] = dict(outputs_equal=entry["equal"], median_ns_per_matrix=times,
                           packed_matrix_bytes=rows*(width//128)*82, distinct=matrices)
    return dict(dispatch_list_ns=median(timings), dispatches=count, worksets=result), budget


def traffic(window):
    """Report aggregate MiB-scaled hardware counts only on complete, unmultiplexed reads."""
    if window["scope"] != "system_wide_imc":
        raise ValueError("Invalid IMC scope")
    if window["status"] == "disabled":
        if not window.get("reason") or any(k in window for k in ("read_bytes", "write_bytes")):
            raise ValueError("Unavailable counter has a traffic estimate")
        return dict(status="disabled", reason=window["reason"], errno=window.get("errno"))
    if (window["status"] != "ok" or not positive(window["elapsed_ns"]) or
            not positive(window["start_ns"]) or len(window["events"]) != 4):
        raise ValueError("Invalid IMC measurement")
    totals = {"data_read": 0, "data_write": 0}
    expected = {(f"uncore_imc_free_running_{i}", k) for i in (0, 1) for k in totals}
    for event in window["events"]:
        key = event["pmu"], event["event"]
        if (key not in expected or event["unit"] != "MiB" or
                not positive(event["bytes_per_count"]) or event["scale"]*2**20 != event["bytes_per_count"] or
                type(event["raw"]) is not int or event["raw"] < 0 or
                not positive(event["running_ns"]) or event["enabled_ns"] != event["running_ns"]):
            raise ValueError("Incomplete or multiplexed IMC count")
        expected.remove(key)
        totals[event["event"]] += event["bytes_per_count"]*event["raw"]
    result = dict(status="ok", scope=window["scope"])
    for direction in ("read", "write"):
        value = totals["data_" + direction]
        if window[direction+"_bytes"] != value or window[direction+"_mib"] != value/2**20:
            raise ValueError("Inconsistent IMC count")
        result[direction+"_gb_s"] = value/window["elapsed_ns"]
    return result


def _trial(trial, arm, reference, count, previous_end):
    if (not isinstance(trial, dict) or set(trial) != intel_kv._FIELDS or trial["arm"] != arm or
            not intel_kv._tokens(trial["inputs"]) or trial["inputs"] != reference["inputs"] or
            intel_kv._predictions(trial) != intel_kv._predictions(reference)):
        raise ValueError("Changed FP16 workload or prediction")
    return intel_kv._timing(trial, count, previous_end)


def validate(output, report, replay_stats):
    """Derive all medians from raw files after normal KV controls succeeded."""
    primary, checksum = read_result(output / "kv.json")
    greedy, greedy_hash = read_result(output / "kv-greedy.json")
    if checksum != report["kv_replay"]["sha256"] or greedy_hash != report["kv_greedy"]["sha256"]:
        raise ValueError("KV controls changed")
    reference = primary["trials"][intel_kv.KV_ORDER.index("fp16")]
    count = reference["dispatches"] // EMISSIONS
    previous = greedy[-1]["start_ns"] + greedy[-1]["elapsed_ns"]
    deadline = report["worker_start_ns"] + report["worker_wall_ns"]
    records, digests = zip(*(read_result(output / path) for path in FILES))
    factors, stages, probes, memory = records
    if (factors["changed"] != CHANGES or any(type(v) is not int for v in factors["changed"].values()) or
            count != 1585 or not isinstance(factors["trials"], list) or len(factors["trials"]) != len(ORDER)):
        raise ValueError("Invalid factor schedule")
    rates = {arm: [] for arm in ARMS}
    host = {arm: [] for arm in ARMS}
    for trial, arm in zip(factors["trials"], ORDER):
        previous = _trial(trial, arm, reference, count, previous)
        rates[arm].append(trial["tok_s"])
        host[arm].append((trial["elapsed_ns"] - sum(trial["queue_ns"]))/EMISSIONS)
    if (stages["frequency_hz"] != report["frequency_hz"] or stages["timestamp_bits"] != report["timestamp_bits"]
            or not intel_kv._tokens(stages["inputs"]) or stages["inputs"] != reference["inputs"]
            or set(stages["replays"]) != set(ARMS)):
        raise ValueError("Invalid fixed replay prefix or clock")
    medians, clocks, span = replay_stats(stages["replays"], reference, dict.fromkeys(ARMS, count),
                                       report["frequency_hz"], report["timestamp_bits"], EMISSIONS)
    sample = memory["trial"]
    end = _trial(sample, "current", reference, count, previous + span)
    probe_summary, probe_ns = controls(probes, count)
    if end + probe_ns > deadline:
        raise ValueError("Profile duration exceeds worker clock")
    windows = {k: traffic(memory[k]) for k in ("idle", "decode")}
    decode = memory["decode"]
    if (decode["status"] == "ok" and (decode["start_ns"] > sample["start_ns"] or
            decode["start_ns"]+decode["elapsed_ns"] < end or decode["start_ns"] < previous+span)):
        raise ValueError("IMC window does not enclose decode")
    return dict(schema_version=1, sha256=dict(zip(FILES, digests)), tok_s=rates,
                median_tok_s={k: median(v) for k, v in rates.items()},
                median_host_ns_per_token={k: median(v) for k, v in host.items()},
                median_stage_ns=medians, replay_clocks=clocks, controls=probe_summary, imc=windows)
