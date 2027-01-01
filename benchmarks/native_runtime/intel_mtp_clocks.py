"""Join verified Intel B3 timing windows to passive GT samples on Linux.

Supply a trusted native-decode.json digest from a fully checked controller
archive. This offline diagnostic checks the evidence link and trial accounting.
It cannot replace full session validation or establish the cause of a slowdown.
"""
import argparse
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


_STACKED = "causal_mtp3_stacked_fp16"
_SHARED = "causal_mtp3_siblings_fp16"
_REDUCED = ("base", "planes", "siblings", "both")
_ARCHIVED = "causal_mtp3_grouped_fp16"
_EIGHT_METHODS = ("causal_mtp3_verifier_fp16", "causal_mtp3_tail_fp16")
_EIGHT = ("base", "down2", "planes", "gu2", "block", "experts2", "fused3", "both")
_FOUR = (("base", "down2", "planes", "both"),) + tuple(
    ("base", "tile", arm, "both") for arm in ("compact", "extended", "signed", "planes")
)


def _read(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Evidence digest mismatch")

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate evidence field")
        return obj

    data = json.loads(raw, object_pairs_hook=unique)
    json.dumps(data, allow_nan=False)
    return data


def _schedule(method, receipt):
    arms = set(receipt["tok_s"])
    if method in _EIGHT_METHODS:
        layouts = (_EIGHT,)
    elif method == "causal_mtp3_delta_mixer_fp16":
        layouts = (("base", "delta_mixer", "qkv_quad", "mixer_reads"),)
    elif method == "causal_mtp3_plane_reads_fp16":
        layouts = (("base", "qkv_reads", "qkv_quad", "mixer_reads"),)
    elif method == "causal_mtp3_qkv_delta_fp16":
        layouts = (("base", "qkv_planes", "qkv_quad", "qkv_delta"),)
    elif method in ("causal_mtp3_qkv_quad_fp16", "causal_mtp3_qkv_norm_fp16"):
        layouts = (("base", "qkv_planes", "qkv_quad", "selective4"),)
    elif method == "causal_mtp3_gu2_block_fp16":
        layouts = (("base", "qkv_planes", "gu2_block", "selective4"),)
    elif method == "causal_mtp3_qkv_fp16":
        layouts = (("base", "qkv_planes", "qkv_tile", "selective4"),)
    elif method == "causal_mtp3_selective_fp16":
        layouts = (("base", "selective", "siblings", "selective4"),)
    elif method == "causal_mtp3_down4_fp16":
        layouts = (("base", "fixed", "down4", "fused3"),)
    elif method == "causal_mtp3_fixed_fp16":
        layouts = (("base", "fixed", "siblings", "fused3"),)
    elif method == _STACKED:
        layouts = (("base", "planes2", "siblings", "fused3"),)
    elif method == _SHARED:
        layouts = (_REDUCED,)
    elif method == _ARCHIVED:
        layouts = _FOUR
    else:
        raise ValueError("Unknown MTP method")
    for layout in layouts:
        if arms == set(layout):
            n = len(layout)
            offsets = (0, 1, 3, 2) if n == 4 else (0, 1, 7, 2, 6, 3, 5, 4)
            order = [layout[(i+j) % n] for i in range(n) for j in offsets]
            return order + order[::-1] if n == 4 else order
    raise ValueError("Unknown B3 arm set")


def _positive(n):
    return type(n) is int and n > 0


def _clocks(samples, threshold):
    # The denominator is the count of observed values, never elapsed time.
    # Zero MHz is a valid reading and remains distinct from an absent sample.
    summary = {"samples": len(samples)}
    for name in ("actual", "requested"):
        key = f"gt_{name}_mhz"
        values = [s[key] for s in samples if s.get(key) is not None]
        summary[name] = dict(observed=len(values), missing=len(samples)-len(values),
                             median_mhz=median(values) if values else None)
        if name == "actual":
            low = sum(v < threshold for v in values)
            summary[name].update(below_count=low, below_share=low/len(values) if values else None)
    return summary


def _trial_cost(trial, stats):
    blocks, queue, steps = trial["blocks"], trial["queue_ns"], trial["step_ns"]
    n, count = len(blocks), trial["submissions"]
    if (not 1 <= n <= 62 or not _positive(count) or count != stats["submissions"] or
            count-n != stats["serial_steps"] or not 0 <= count-n < 3 or
            len(queue) != count or len(steps) != count or
            any(not _positive(q) or not _positive(dt) or q > dt for q, dt in zip(queue, steps)) or
            sum(steps) > trial["elapsed_ns"]):
        raise ValueError("Invalid queue or serial tail")
    cursor = 0
    for block in blocks:
        k = block["committed"]
        if (not _positive(k) or k > 3 or cursor+3 > 64 or
                type(block["cursor"]) is not int or block["cursor"] != cursor):
            raise ValueError("Invalid B3 block boundary")
        cursor += k
    if cursor + count - n != 64 or len(trial["tokens"]) != 64:
        raise ValueError("Incomplete TG64 trial")
    return n, sum(queue[:n])


def analyze(native, mtp, digest, threshold_mhz=800):
    """Return all trials, including windows with no usable clock samples."""
    if not _positive(threshold_mhz):
        raise ValueError("Expected a positive MHz threshold")
    session = _read(native, digest)
    if (session["status"] != "ok" or session["phase"] != "complete" or
            session["type"] != "bytespec_intel_decode" or session["target_backend"] != "level_zero"):
        raise ValueError("Expected a completed Intel decode session")
    report = session["mtp4"]
    data = _read(mtp, report["sha256"])
    if report["method"] != data["method"]:
        raise ValueError("MTP method mismatch")
    receipt = report["triple"]
    order = _schedule(data["method"], receipt)
    trials = data["triple"]["trials"]
    if (not isinstance(trials, list) or [t["arm"] for t in trials] != order or
            any(set(receipt[key]) != set(order) for key in ("median_tok_s", "stats", "times"))):
        raise ValueError("Changed B3 schedule or arm coverage")

    start, wall = session["worker_start_ns"], session["worker_wall_ns"]
    if not _positive(start) or not _positive(wall):
        raise ValueError("Invalid worker interval")
    samples, stamps = session["samples"], []
    for sample in samples:
        stamp = sample["monotonic_ns"]
        if (not _positive(stamp) or not start <= stamp <= start+wall or
                (stamps and stamp <= stamps[-1])):
            raise ValueError("Invalid clock sample order")
        stamps.append(stamp)
        for key in ("gt_actual_mhz", "gt_requested_mhz"):
            value = sample.get(key)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Invalid MHz sample")

    rows, previous = [], start
    for index, trial in enumerate(trials):
        arm, t, dt = trial["arm"], trial["start_ns"], trial["elapsed_ns"]
        if (not _positive(t) or not _positive(dt) or t < previous or t+dt > start+wall or
                trial["tok_s"] != 64e9/dt):
            raise ValueError("Invalid trial interval or rate")
        previous = t+dt
        n, verify = _trial_cost(trial, receipt["stats"][arm])
        # The supervisor and worker use the same monotonic timebase on Linux.
        window = samples[bisect_left(stamps, t):bisect_left(stamps, t+dt)]
        rows.append(dict(index=index, arm=arm, elapsed_ns=dt, tok_s=64e9/dt,
                         full_blocks=n, verify_queue_ns=verify, verifier_ms_block=verify/n/1e6,
                         clocks=_clocks(window, threshold_mhz)))
    summaries = {}
    for arm in dict.fromkeys(order):
        group = [row for row in rows if row["arm"] == arm]
        rates = [row["tok_s"] for row in group]
        if (len(group) != 8 or receipt["tok_s"][arm] != rates or
                receipt["median_tok_s"][arm] != median(rates) or
                [t["verify_queue_ns"] for t in receipt["times"][arm]] !=
                [row["verify_queue_ns"] for row in group]):
            raise ValueError("Changed B3 rate, median or verifier cost")
        clocks = [row["clocks"]["actual"] for row in group]
        summaries[arm] = dict(
            trials=len(group), median_tok_s=median(rates),
            median_verifier_ms_block=median(row["verifier_ms_block"] for row in group),
            actual_samples=sum(c["observed"] for c in clocks),
            below_count=sum(c["below_count"] for c in clocks),
            unsampled_trials=sum(c["observed"] == 0 for c in clocks),
            low_median_trials=sum(c["observed"] > 0 and c["median_mhz"] < threshold_mhz for c in clocks))
    return dict(native_sha256=digest, mtp_sha256=report["sha256"], threshold_mhz=threshold_mhz,
                trials=rows, arms=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("mtp", type=Path)
    parser.add_argument("--sha256", required=True, help="Trusted native-decode.json SHA-256")
    parser.add_argument("--threshold-mhz", type=int, default=800)
    args = parser.parse_args()
    try:
        result = analyze(args.native, args.mtp, args.sha256, args.threshold_mhz)
    except (KeyError, TypeError, ValueError, OSError, OverflowError, AttributeError):
        parser.error("Invalid Intel decode evidence, digest or clock threshold")
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
