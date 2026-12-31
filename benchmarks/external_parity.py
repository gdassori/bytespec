"""Compare independently collected, teacher-forced Qwen4 logits offline.

This consumer never runs either inference engine. Agreement on synthetic
fixtures is not evidence of checkpoint parity or inference performance.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value, width):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{%d}" % width, value) is not None


def validate(trace):
    require(isinstance(trace, dict), "Expected trace object")
    require(type(trace.get("schema_version")) is int and trace["schema_version"] == 1,
            "Unsupported schema")
    for key in ("core_sha256", "ple_sha256", "tokenizer_sha256"):
        require(digest(trace.get(key), 64), f"Invalid {key}")
    require(digest(trace.get("revision"), 40), "Invalid source revision")
    require(trace.get("engine") in ("bytespec", "external-oracle"), "Invalid engine role")
    size = trace.get("vocab_size")
    require(type(size) is int and size > 1, "Invalid vocabulary size")
    seed = trace.get("seed")
    rows = trace.get("rows")
    require(isinstance(seed, list) and seed and isinstance(rows, list) and rows,
            "Missing seed or rows")
    def valid_id(token):
        return type(token) is int and 0 <= token < size
    require(all(map(valid_id, seed)), "Invalid seed token")
    for index, row in enumerate(rows):
        require(isinstance(row, dict), "Invalid row")
        pos = row.get("position")
        require(type(pos) is int and pos == len(seed) + index - 1, "Noncontiguous position")
        require(valid_id(row.get("forced_next")), "Invalid forced token")
        logits = row.get("logits")
        require(isinstance(logits, list) and len(logits) == size, "Incomplete logits")
        require(all(type(x) in (float, int) and math.isfinite(x) for x in logits),
                "Nonfinite or invalid logit")


def validate_workload(workload, native, oracle, expected_rows, *, atol, rtol):
    """Bind both traces to an independently selected model and token sequence."""
    require(isinstance(workload, dict), "Expected workload object")
    require(type(workload.get("schema_version")) is int and workload["schema_version"] == 1,
            "Unsupported workload schema")
    for key in ("core_sha256", "ple_sha256", "tokenizer_sha256"):
        require(digest(workload.get(key), 64), f"Invalid workload {key}")
        require(workload[key] == native[key] == oracle[key], f"Unexpected workload {key}")
    for key, trace in (("native_revision", native), ("oracle_revision", oracle)):
        require(digest(workload.get(key), 40), f"Invalid workload {key}")
        require(workload[key] == trace["revision"], f"Unexpected workload {key}")
    for key, actual in (("atol", atol), ("rtol", rtol)):
        pinned = workload.get(key)
        require(type(pinned) in (int, float) and math.isfinite(pinned) and pinned >= 0,
                f"Invalid workload {key}")
        require(pinned == actual, f"Unexpected workload {key}")
    size = workload.get("vocab_size")
    require(type(size) is int and size == native["vocab_size"] == oracle["vocab_size"],
            "Unexpected workload vocabulary size")
    for key in ("seed", "forced_next"):
        tokens = workload.get(key)
        require(isinstance(tokens, list) and tokens and
                all(type(t) is int and 0 <= t < size for t in tokens),
                f"Invalid workload {key}")
    require(workload["seed"] == native["seed"] == oracle["seed"], "Unexpected workload seed")
    require(len(workload["forced_next"]) == expected_rows, "Unexpected workload length")
    for trace in (native, oracle):
        require(workload["forced_next"] == [row["forced_next"] for row in trace["rows"]],
                "Unexpected workload forced sequence")


def compare_logits(x, y, *, atol, rtol):
    """Reduce a validated pair of full-vocabulary rows in one pass."""
    require(len(x) == len(y) and len(x) > 0, "Incomplete logit pair")
    top_a = top_b = 0
    max_abs = 0.0
    max_abs_token = 0
    first_violation_token = None
    violations = 0
    for index, (u, v) in enumerate(zip(x, y)):
        # Strict greater-than preserves the lowest token ID on ties.
        if u > x[top_a]:
            top_a = index
        if v > y[top_b]:
            top_b = index
        error = abs(u - v)
        limit = atol + rtol * abs(v)
        if not math.isfinite(error) or not math.isfinite(limit):
            raise ValueError("Nonfinite error or tolerance")
        if error > max_abs:
            max_abs = error
            max_abs_token = index
        if error > limit:
            if first_violation_token is None:
                first_violation_token = index
            violations += 1
    return dict(native_top1=top_a, oracle_top1=top_b,
                max_abs=max_abs, max_abs_token=max_abs_token,
                violations=violations, first_violation_token=first_violation_token)


def compare(native, oracle, *, atol, rtol, expected_rows, workload):
    require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0
                for v in (atol, rtol)), "Invalid tolerances")
    validate(native)
    validate(oracle)
    require(native["engine"] == "bytespec" and oracle["engine"] == "external-oracle",
            "Expected native and external roles")
    for key in ("core_sha256", "ple_sha256", "tokenizer_sha256", "vocab_size", "seed"):
        require(native[key] == oracle[key], f"Mismatched {key}")
    require(type(expected_rows) is int and expected_rows > 0 and
            len(native["rows"]) == len(oracle["rows"]) == expected_rows,
            "Incomplete position coverage")
    validate_workload(workload, native, oracle, expected_rows, atol=atol, rtol=rtol)
    results = []
    for a, b in zip(native["rows"], oracle["rows"]):
        require(a["forced_next"] == b["forced_next"], "Divergent teacher-forced prefix")
        x, y = a["logits"], b["logits"]
        results.append(dict(position=a["position"], **compare_logits(x, y, atol=atol, rtol=rtol)))
    return dict(status="pass" if all(r["native_top1"] == r["oracle_top1"] and not r["violations"]
                                     for r in results) else "fail",
                scope="teacher-forced full logits; not free-running generation",
                native_revision=native["revision"], oracle_revision=oracle["revision"],
                atol=atol, rtol=rtol, expected_rows=expected_rows, rows=results)


def load(path):
    raw = Path(path).read_bytes()
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "Duplicate JSON key")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique), hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native")
    parser.add_argument("oracle")
    parser.add_argument("--native-trace-sha256", required=True,
                        help="Expected native trace digest from a collection receipt")
    parser.add_argument("--oracle-trace-sha256", required=True,
                        help="Expected external trace digest from a collection receipt")
    parser.add_argument("--workload", required=True, help="Independently pinned workload JSON, including atol and rtol")
    parser.add_argument("--workload-sha256", required=True,
                        help="Expected raw workload digest from an independent receipt")
    parser.add_argument("--atol", type=float, required=True)
    parser.add_argument("--rtol", type=float, required=True)
    parser.add_argument("--expected-rows", type=int, required=True)
    args = parser.parse_args()
    try:
        native, a = load(args.native)
        oracle, b = load(args.oracle)
        workload, w = load(args.workload)
        for role, actual, expected in (("Native", a, args.native_trace_sha256),
                                       ("Oracle", b, args.oracle_trace_sha256)):
            require(digest(expected, 64), f"Invalid expected {role.lower()} trace digest")
            require(actual == expected, f"{role} trace digest mismatch")
        require(digest(args.workload_sha256, 64), "Invalid expected workload digest")
        require(w == args.workload_sha256, "Workload digest mismatch")
        report = compare(native, oracle, atol=args.atol, rtol=args.rtol,
                         expected_rows=args.expected_rows, workload=workload)
        report.update(native_trace_sha256=a, oracle_trace_sha256=b, workload_sha256=w)
        print(json.dumps(report, allow_nan=False, sort_keys=True))
        return int(report["status"] != "pass")
    except (ValueError, TypeError, OverflowError, OSError) as exc:
        parser.exit(2, f"Invalid evidence: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
