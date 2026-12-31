"""Conditional verifier budget for previously admitted 64-token MTP receipts.

This is an offline sensitivity calculation, not an inference benchmark. It
holds all non-verification wall time and the accepted stream fixed.
"""
import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median


def _ns(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Invalid nanosecond duration")
    return value


def trial_budget(trial):
    """Partition one complete trial without double-counting queue intervals."""
    elapsed = _ns(trial["elapsed_ns"])
    blocks = trial["blocks"]
    steps, queues = trial["step_ns"], trial["queue_ns"]
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Missing verification blocks")
    width = len(blocks[0]["proposals"]) + 1
    cursor = 0
    for block in blocks:
        n = block["committed"]
        if (width not in (3, 4) or len(block["proposals"]) != width - 1 or
                type(n) is not int or not 1 <= n <= width or
                block["cursor"] != cursor or cursor + width > 64):
            raise ValueError("Invalid verification coverage")
        cursor += n
    tail = 64 - cursor
    if not 0 <= tail < width or len(steps) != len(blocks) + tail or len(queues) != len(steps):
        raise ValueError("Incomplete serial tail or step timings")
    if len(trial["tokens"]) != 64 or not isclose(trial["tok_s"], 64e9 / elapsed, rel_tol=1e-9):
        raise ValueError("Inconsistent decode rate")
    if sum(map(_ns, steps)) > elapsed:
        raise ValueError("Steps exceed wall time")
    if any(_ns(q) > s for q, s in zip(queues, steps, strict=True)):
        raise ValueError("Queue exceeds step time")
    parts = dict(verify_ns=sum(queues[:len(blocks)]), draft_ns=0, prime_ns=0,
                 gather_ns=0, tail_ns=sum(steps[len(blocks):]))
    for i, block in enumerate(blocks):
        draft, prime, gather = map(_ns, (block["draft_wall_ns"], block["prime_wall_ns"], block["gather_ns"]))
        if draft + prime + gather + queues[i] > steps[i]:
            raise ValueError("Overlapping stage durations")
        parts["draft_ns"] += draft
        parts["prime_ns"] += prime
        parts["gather_ns"] += gather
    parts["unattributed_ns"] = elapsed - sum(parts.values())
    return dict(elapsed_ns=elapsed, full_blocks=len(blocks), serial_steps=tail, **parts)


def summarize_budget(trials, goal):
    """Solve the median-rate target under a common verifier-time multiplier."""
    if (type(goal) not in (int, float) or not isfinite(goal) or goal <= 0 or len(trials) != 8):
        raise ValueError("Expected a positive goal and eight trials")
    samples = [trial_budget(t) for t in trials]
    if len({(s["full_blocks"], s["serial_steps"]) for s in samples}) != 1:
        raise ValueError("Changed rollout coverage")
    verify = [s["verify_ns"] for s in samples]
    other = [s["elapsed_ns"] - v for s, v in zip(samples, verify, strict=True)]

    def rate(scale):
        return median(64e9 / (o + scale * v) for o, v in zip(other, verify, strict=True))

    current, ceiling = rate(1), rate(0)
    if current >= goal:
        scale = 1.0
    elif ceiling < goal:
        scale = None
    else:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if rate(mid) >= goal:
                lo = mid
            else:
                hi = mid
        scale = lo
    return dict(goal_tok_s=goal, current_median_tok_s=current,
                zero_verifier_conditional_tok_s=ceiling, verifier_scale=scale,
                required_verifier_reduction=None if scale is None else 1 - scale,
                samples=samples)


def main():
    from benchmarks.native_runtime.intel_mtp_diagnostics import ARMS, summarize

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--sha256", required=True, help="Independently verified evidence digest")
    parser.add_argument("--section", choices=ARMS, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--goal", type=float, required=True)
    args = parser.parse_args()
    raw = args.evidence.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != args.sha256:
        parser.error("Evidence digest mismatch")
    data = json.loads(raw)
    summarize(data, args.section, args.arm)
    trials = [t for t in data[args.section]["trials"] if t["arm"] == args.arm]
    result = summarize_budget(trials, args.goal)
    print(json.dumps(dict(evidence_sha256=digest, section=args.section, arm=args.arm,
                          conditional_model="fixed_rollout_and_non_verifier_time", **result), indent=2))


if __name__ == "__main__":
    main()
