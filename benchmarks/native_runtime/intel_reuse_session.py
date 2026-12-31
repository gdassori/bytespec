"""Verify measured throughput, causal parity and expert grouping evidence."""
from statistics import median

from benchmarks.native_runtime import intel_kv, intel_oracle, intel_reuse
from benchmarks.native_runtime.decode_session import EMISSIONS, positive, read_result

FILE = "reuse4.json"
GROUPED = ("down", "gate_up", "both")
ARMS = ("quad", *GROUPED)
# Williams square, including all ordered transitions inside the four blocks.
ORDER = tuple(ARMS[(i+j) % 4] for i in range(4) for j in (0, 1, 3, 2))


def validate(output, report, replay_stats):
    base, checksum = read_result(output / intel_oracle.FILE)
    data, digest = read_result(output / FILE)
    if checksum != report["oracle4"]["sha256"]:
        raise ValueError("Changed serial/quad control")
    trials, replays = data["trials"], data["replays"]
    if (data["method"] != intel_oracle.METHOD or type(data["seed"]) is not int or
            data["seed"] != base["seed"] or not isinstance(trials, list) or
            len(trials) != len(ORDER) or set(replays) != set(ARMS)):
        raise ValueError("Invalid expert reuse schedule")
    target = base["replays"]["quad"]
    predictions = intel_kv._predictions(target)
    previous = target["start_ns"] + target["wall_ns"]
    rates = {a: [] for a in ARMS}
    calls = {a: 1585 if a == "quad" else 1625 for a in ARMS}
    for trial, arm in zip(trials, ORDER, strict=True):
        if (set(trial) != intel_kv._FIELDS or trial["arm"] != arm or
                not intel_kv._tokens(trial["inputs"]) or trial["inputs"] != predictions[:-1] or
                intel_kv._predictions(trial) != predictions):
            raise ValueError("Changed expert reuse inputs or predictions")
        previous = intel_kv._timing(trial, calls[arm], previous, submissions=EMISSIONS // 4)
        rates[arm].append(trial["tok_s"])

    clocks = {}
    control = dict(first_token=predictions[0], tokens=predictions[4::4])
    for arm in ARMS:
        replay = replays[arm]
        labels = dict(target["dispatches"])
        if arm in GROUPED:
            labels["expert_groups"] = 40
        if (not positive(replay["start_ns"]) or replay["start_ns"] < previous or
                intel_kv._predictions(replay) != predictions or replay["dispatches"] != labels or
                any(replay[k] != target[k] for k in ("hidden_sha256", "state_sha256"))):
            raise ValueError("Expert reuse changed replay state or commands")
        _, clock, wall = replay_stats({arm: replay}, control, {arm: calls[arm]},
                                      report["frequency_hz"], report["timestamp_bits"], EMISSIONS // 4)
        previous = replay["start_ns"] + wall
        clocks.update(clock)
    if previous > report["worker_start_ns"] + report["worker_wall_ns"]:
        raise ValueError("Reuse replay exceeds worker lifetime")
    medians = {a: median(v) for a, v in rates.items()}
    return dict(sha256=digest, tok_s=rates, median_tok_s=medians, replay_clocks=clocks,
                speedup_vs_quad={a: medians[a] / medians["quad"] for a in GROUPED},
                overlap=intel_reuse.summarize(data["routes"], data["tiers"]))
