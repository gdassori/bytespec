"""Validate a fixed-input FP32 versus FP16 KV diagnostic independently of greedy decode."""
import math
from statistics import median

from benchmarks.native_runtime.decode_session import EMISSIONS, positive, read_result, valid_token


KV_ORDER = ("fp32", "fp16", "fp16", "fp32") * 2
# Ten attention layers, keys and values, 65 positions, two heads of width 256.
_ELEMENTS = 10 * 2 * (EMISSIONS + 1) * 2 * 256
ACTIVE_KV_BYTES = {"fp32": 4 * _ELEMENTS, "fp16": 2 * _ELEMENTS}
_FIELDS = {"arm", "inputs", "first_token", "tokens", "step_ns", "queue_ns", "warm_ns",
           "start_ns", "elapsed_ns", "tok_s", "submissions", "dispatches"}


def _tokens(values):
    return isinstance(values, list) and len(values) == EMISSIONS and all(map(valid_token, values))


def _predictions(record):
    if (not isinstance(record, dict) or not valid_token(record.get("first_token"))
            or not _tokens(record.get("tokens"))):
        raise ValueError("Invalid KV prediction sequence")
    return [record["first_token"], *record["tokens"]]


def _timing(trial, dispatches, previous_end, *, submissions=EMISSIONS, extra_dispatches=0):
    steps, queue = trial["step_ns"], trial["queue_ns"]
    warm, start, elapsed = trial["warm_ns"], trial["start_ns"], trial["elapsed_ns"]
    rate = trial["tok_s"]
    if (not positive(trial["submissions"]) or trial["submissions"] != submissions
            or not positive(trial["dispatches"]) or trial["dispatches"] != submissions * dispatches + extra_dispatches
            or any(not isinstance(v, list) or len(v) != submissions or not all(map(positive, v))
                   for v in (steps, queue))
            or any(q > s for q, s in zip(queue, steps))
            or not all(map(positive, (warm, start, elapsed)))
            or start - warm < previous_end or sum(steps) > elapsed
            or type(rate) not in (int, float) or not 0 < rate <= EMISSIONS * 1e9
            or not math.isclose(rate, EMISSIONS * 1e9 / elapsed, rel_tol=1e-10)):
        raise ValueError("Invalid KV timing or workload")
    return start + elapsed


def validate(path, reference, dispatches, *, previous_end=0):
    """Compare identical input prefixes, even when FP16 predicts a different ID."""
    data, digest = read_result(path)
    if (not positive(dispatches) or not isinstance(data, dict)
            or set(data) != {"active_kv_bytes", "trials"}
            or data["active_kv_bytes"] != ACTIVE_KV_BYTES
            or not all(map(positive, data["active_kv_bytes"].values()))
            or not isinstance(data["trials"], list) or len(data["trials"]) != len(KV_ORDER)):
        raise ValueError("Invalid KV diagnostic geometry")

    expected = _predictions(reference)
    # The seed yields prediction zero. All timed inputs come from the
    # reference, never from a previous FP16 prediction in this trial.
    inputs = expected[:-1]
    rates = {"fp32": [], "fp16": []}
    total = 0
    half = None
    for arm, trial in zip(KV_ORDER, data["trials"]):
        if not isinstance(trial, dict) or set(trial) != _FIELDS or trial["arm"] != arm:
            raise ValueError("Invalid KV trial order or fields")
        if not _tokens(trial["inputs"]) or trial["inputs"] != inputs:
            raise ValueError("KV inputs differ from the fixed reference prefix")
        predictions = _predictions(trial)
        if arm == "fp32":
            if predictions != expected:
                raise ValueError("FP32 KV predictions differ from the greedy reference")
        elif half is None:
            half = predictions
        elif predictions != half:
            raise ValueError("FP16 KV predictions are not repeatable")

        previous_end = _timing(trial, dispatches, previous_end)
        total += trial["warm_ns"] + trial["elapsed_ns"]
        rates[arm].append(trial["tok_s"])

    difference = next((dict(index=i, expected=a, actual=b)
                       for i, (a, b) in enumerate(zip(expected, half)) if a != b), None)
    medians = {arm: median(values) for arm, values in rates.items()}
    return dict(method="fixed_inputs", greedy=False, median_tok_s=medians, tok_s=rates,
                speedup=medians["fp16"] / medians["fp32"], matches_fp32=difference is None,
                first_difference=difference, active_kv_bytes=data["active_kv_bytes"],
                sha256=digest, total_ns=total, end_ns=previous_end)



def validate_greedy(path, reference, dispatches, previous_end, deadline):
    """Report the actual FP16 decode independently of the fixed input rates."""
    trials, digest = read_result(path)
    if not isinstance(trials, list) or len(trials) != 2:
        raise ValueError("Missing greedy FP16 controls")
    predictions = []
    for trial in trials:
        if (not isinstance(trial, dict) or set(trial) != _FIELDS - {"inputs"} or trial["arm"] != "fp16"):
            raise ValueError("Invalid greedy FP16 record")
        previous_end = _timing(trial, dispatches, previous_end)
        predictions.append(_predictions(trial))
    if previous_end > deadline or predictions[0] != predictions[1]:
        raise ValueError("Inconsistent greedy FP16 execution")
    expected = _predictions(reference)
    difference = next((dict(index=i, expected=a, actual=b)
                       for i, (a, b) in enumerate(zip(expected, predictions[0])) if a != b), None)
    rates = [t["tok_s"] for t in trials]
    return dict(kv="fp16", method="greedy", tok_s=rates, median_tok_s=median(rates),
                matches_fp32=difference is None, first_difference=difference, sha256=digest)
