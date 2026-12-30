"""Offline raw-key attribution for validated T-Qwen4 CPU profiles.

Keep the historical summary intact. These are host operator timings, not
individual kernel timings, physical traffic, or model-quality measurements.
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import json

from benchmarks import thinkpad_session as hw
from benchmarks.tqwen import summary


def family(op, name):
    """Classify known normalized weight names, leaving unfamiliar ones explicit."""
    name = name.lower()
    if op == "MUL_MAT_ID":
        return "routed"
    if op == "GET_ROWS" and name in ("per_layer_token_embd", "per_layer_token_embd.weight"):
        return "engram lookup"
    if op != "MUL_MAT":
        return "operator:" + op
    if name in ("output.weight", "output_lo.weight", "output_hi.weight"):
        return "output head"
    if name.startswith("output_hc_"):
        return "output hyperconnection"
    if name.startswith("hc_attn_"):
        return "attention hyperconnection"
    if name.startswith("attn_"):
        return "attention projections"
    if name.startswith("ssm_"):
        return "ssm projections"
    if name.startswith("ffn_") and name.endswith(("_shexp.weight", "_shared.weight")):
        return "shared expert"
    if name in ("ffn_gate_inp.weight", "router.weight"):
        return "router"
    return "other matrix"


def _mode(passes, indices, validated):
    raw_totals = defaultdict(lambda: [0, 0, 0, 0, 0])
    groups = defaultdict(lambda: [0, 0])
    token_count = validated["measured_tokens_per_mode"]
    pass_totals = []
    for position, i in enumerate(indices):
        total = 0
        for token in passes[i]["tokens"]:
            accounted = 0
            for op, fmt, name, ns, calls, active, slots in token["ops"]:
                row = raw_totals[op, fmt, name]
                row[position] += ns
                row[2] += calls
                row[3] += active
                row[4] += slots
                groups[family(op, name), fmt.upper()][position] += ns
                accounted += ns
            residual = token["decode_ns"] - accounted
            groups["dispatch and untraced decode", ""][position] += residual
            groups["greedy selection", ""][position] += token["greedy_ns"]
            total += token["decode_ns"] + token["greedy_ns"]
        pass_totals.append(total)

    if pass_totals != validated["pass_ns"][2:4]:
        raise ValueError("Trace pass accounting mismatch")
    for p, total in enumerate(pass_totals):
        if sum(row[p] for row in groups.values()) != total:
            raise ValueError("Attribution does not reconcile with traced wall time")
    traced = sum(pass_totals)

    def timing(row):
        ns = sum(row[:2])
        return dict(total_ns=ns, mean_ms=ns / token_count / 1e6,
                    percent=100 * ns / traced, pass_ns=row[:2])

    by_key = []
    for (op, fmt, name), row in sorted(raw_totals.items(),
                                       key=lambda item: (-sum(item[1][:2]), item[0])):
        by_key.append(dict(op=op, format=fmt, weight=name, family=family(op, name),
                           calls=row[2], active_products=row[3], product_slots=row[4],
                           **timing(row)))
    by_group = [
        dict(family=group, format=fmt or None, **timing(row))
        for (group, fmt), row in sorted(groups.items(),
                                        key=lambda item: (-sum(item[1]), item[0]))
    ]
    return dict(measured_tokens=token_count, traced_total_ns=traced,
                traced_pass_ns=pass_totals, plain_tokens_s=validated["plain_tokens_s"],
                trace_over_plain=validated["trace_over_plain"],
                by_raw_key=by_key, by_group=by_group)


def analyze(raw):
    """Validate the original profile before regrouping its recorded operations."""
    passes = raw["passes"]
    if len(passes) == 5:
        validated = summary.summarize(raw)
        return dict(modes={"stock": _mode(passes, (2, 3), validated)})
    if len(passes) == 9:
        validated = summary.compare_u27(raw)
        return dict(
            modes={key: _mode(passes, indices, validated[key])
                   for key, indices in (("stock", (5, 8)), ("cached", (6, 7)))},
            comparison={k: v for k, v in validated.items() if k not in ("stock", "cached")})
    raise ValueError("Expected a complete five-pass or nine-pass profile")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def analyze_report(data):
    """Recheck the stored summary and bind the offline output to source bytes."""
    report = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    if (type(report) is not dict or type(report.get("schema_version")) is not int
            or report["schema_version"] not in (1, 2) or report.get("status") != "ok"
            or report.get("phase") != "complete"):
        raise ValueError("Expected a complete profile report")
    if report["schema_version"] == 2:
        hw.require_telemetry_policy(report)
        samples = report.get("conditions")
        if (not isinstance(samples, list) or not samples
                or any(not isinstance(s, dict) or s.get("ac_online") is not True
                       or "cpu_max_c" not in s or not hw.valid_temperature(s["cpu_max_c"])
                       for s in samples)):
            raise ValueError("Invalid profile observations")
    elif ("thermal_policy" in report or report.get("start_below_c", 80) != 80
          or report.get("stop_at_c", 95) != 95):
        raise ValueError("Unexpected legacy profile policy")
    raw = report["raw"]
    kind = report.get("type")
    if kind == "tqwen_cpu_profile":
        expected = summary.summarize(raw)
    elif kind == "tqwen_cpu_u27_abba":
        expected = summary.compare_u27(raw)
    else:
        raise ValueError("Unknown profile type")
    if report["summary"] != expected:
        raise ValueError("Stored profile summary differs from raw evidence")
    return dict(schema_version=1, type="offline_tqwen_attribution",
                profile_sha256=sha256(data).hexdigest(),
                recorded_identity={key: report[key] for key in
                                   ("git_revision", "run_id", "attempt")},
                scope="Host operator timing; recorded identity is not independently authenticated",
                **analyze(raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = analyze_report(args.input.read_bytes())
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
