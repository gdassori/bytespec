"""Validate perfect-draft verification separately from real greedy throughput."""
from collections import Counter
import re
from statistics import median

from benchmarks.native_runtime import intel_graph, intel_kv
from benchmarks.native_runtime.decode_session import EMISSIONS, positive, read_result
from benchmarks.native_runtime.decode_worker import SEED

FILE = "oracle4.json"
METHOD = "perfect_draft_fp16"
WIDTHS = {"serial": 1, "quad": 4}
ORDER = ("serial", "quad", "quad", "serial") * 2


def state_bytes(spans):
    # Every slot of each four-way recurrent ring, causal convolution
    # history, PLE history and both KV buffers including reserved capacity.
    sizes = Counter({4*4096*128: 30, 6*8192: 30, 65*8192: 1, 65*512: 20})
    if not isinstance(spans, list) or len(spans) != sum(sizes.values()):
        raise ValueError("Incomplete oracle state")
    end = 2
    for offset, size in spans:
        if (not positive(offset) or not positive(size) or offset < end or
                offset+size > intel_graph.ARENA_FLOATS or sizes[size] <= 0):
            raise ValueError("Invalid oracle state range")
        sizes[size] -= 1
        end = offset + size
    return 4 * sum(size for _, size in spans)


def validate(output, report, replay_stats):
    data, digest = read_result(output / FILE)
    greedy, greedy_hash = read_result(output / "kv-greedy.json")
    traffic, traffic_hash = read_result(output / "traffic.json")
    if (greedy_hash != report["kv_greedy"]["sha256"] or
            traffic_hash != report["bottleneck"]["sha256"]["traffic.json"]):
        raise ValueError("Changed oracle controls")
    predictions = intel_kv._predictions(greedy[0])
    inputs = predictions[:-1]
    trials, replays = data["trials"], data["replays"]
    if (data["method"] != METHOD or type(data["seed"]) is not int or data["seed"] != SEED or
            not isinstance(trials, list) or len(trials) != len(ORDER) or set(replays) != set(WIDTHS)):
        raise ValueError("Invalid oracle experiment")
    size = state_bytes(data["state_spans"])
    previous = traffic["trial"]["start_ns"] + traffic["trial"]["elapsed_ns"]
    rates = {arm: [] for arm in WIDTHS}
    for trial, arm in zip(trials, ORDER, strict=True):
        if (set(trial) != intel_kv._FIELDS or trial["arm"] != arm or
                not intel_kv._tokens(trial["inputs"]) or trial["inputs"] != inputs or
                intel_kv._predictions(trial) != predictions):
            raise ValueError("Oracle inputs or predictions diverged from greedy KV16")
        previous = intel_kv._timing(trial, 1585, previous, submissions=EMISSIONS // WIDTHS[arm])
        rates[arm].append(trial["tok_s"])

    clocks = {}
    for arm, width in WIDTHS.items():
        replay = replays[arm]
        if (not positive(replay["start_ns"]) or replay["start_ns"] < previous or
                intel_kv._predictions(replay) != predictions or
                replay["dispatches"] != replays["serial"]["dispatches"]):
            raise ValueError("Invalid oracle replay")
        # Each timestamp interval ends with the final prediction in a block.
        control = dict(first_token=predictions[0], tokens=predictions[width::width])
        _, clock, wall = replay_stats({arm: replay}, control, {arm: 1585},
                                      report["frequency_hz"], report["timestamp_bits"],
                                      EMISSIONS // width)
        previous = replay["start_ns"] + wall
        clocks.update(clock)
    if previous > report["worker_start_ns"] + report["worker_wall_ns"]:
        raise ValueError("Oracle replay exceeds worker lifetime")
    for key in ("hidden_sha256", "state_sha256"):
        value = replays["serial"][key]
        if not re.fullmatch("[0-9a-f]{64}", value) or value != replays["quad"][key]:
            raise ValueError(f"Oracle replay mismatch in {key}")
    medians = {a: median(v) for a, v in rates.items()}
    return dict(method=METHOD, sha256=digest, tok_s=rates, median_tok_s=medians,
                speedup=medians["quad"]/medians["serial"], replay_clocks=clocks,
                state_bytes=size, state_sha256=replays["serial"]["state_sha256"],
                hidden_sha256=replays["serial"]["hidden_sha256"])
