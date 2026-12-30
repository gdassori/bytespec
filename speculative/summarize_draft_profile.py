"""Summarize matched draft profiles against their exact offline trace manifest."""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from math import isfinite
from pathlib import Path
import argparse
import json
import re

from speculative.calibration import AcceptanceCalibration
from speculative.profile_drafter import depth_consistency, warm_sample_median
from speculative.trace_manifest import _unique_object, load_manifest


_TIMING_SCOPE = "host wall-clock, full-prefix proposal; no DRAM counters"


def _requests(manifest, config):
    depths, offsets = config["depths"], config["offsets"]
    for values, minimum in ((depths, 1), (offsets, 0)):
        if (type(values) is not list or not values
                or any(type(x) is not int or x < minimum for x in values)
                or len(set(values)) != len(values)):
            raise ValueError("Invalid depth or offset grid")
    expected = {}
    for case in manifest.cases:
        for offset in offsets:
            prefix = len(case.prompt) + offset
            remaining = min(case.max_new_tokens - offset, manifest.context_limit - prefix)
            if offset < len(case.continuation) and remaining > 1:
                for depth in depths:
                    expected[case.id, offset, depth] = (case, prefix, remaining)
    if not expected:
        raise ValueError("No positive draft requests")
    return expected


def _check_row(manifest, row, pending, repeats):
    offset, depth, k = row["offset"], row["depth"], row["effective_depth"]
    accepted = row["accepted_prefix_tokens"]
    if any(type(x) is not int for x in
           (offset, depth, k, row["prefix_tokens"], row["remaining"], accepted)):
        raise ValueError("Invalid row counts")
    request = pending.pop((row["case"], offset, depth), None)
    if request is None:
        raise ValueError("Duplicate or unexpected draft request")
    case, prefix, remaining = request
    if (row["prefix_tokens"] != prefix or row["remaining"] != remaining
            or k != min(depth, remaining - 1)):
        raise ValueError("Inconsistent request budget")

    tokens = row["proposal"]
    if (type(tokens) is not list or not 1 <= len(tokens) <= k
            or any(type(t) is not int or not 0 <= t < manifest.vocab_size for t in tokens)
            or manifest.eos in tokens[:-1] or (len(tokens) < k and tokens[-1] != manifest.eos)):
        raise ValueError("Invalid draft proposal")
    truth = case.continuation[offset:offset + len(tokens)]
    matched = next((i for i, (a, b) in enumerate(zip(tokens, truth)) if a != b), len(truth))
    if accepted != matched:
        raise ValueError("Accepted prefix disagrees with manifest")

    samples = row["sample_seconds"]
    if (type(samples) is not list or len(samples) != repeats
            or any(type(t) not in (int, float) or not isfinite(t) or t < 0
                   for t in (row["first_call_seconds"], row["median_seconds"], *samples))
            or row["median_seconds"] != warm_sample_median(samples)):
        raise ValueError("Invalid draft timing")
    return case.workload, len(truth)


def _median_nonnegative(values):
    """Median of nonempty, finite nonnegative samples without sum overflow."""
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return ordered[mid - 1] + (ordered[mid] - ordered[mid - 1]) / 2


def _summarize_device(manifest, rows, expected, repeats):
    pending = expected.copy()
    groups = defaultdict(list)
    for row in rows:
        workload, observed = _check_row(manifest, row, pending, repeats)
        groups[workload, row["effective_depth"], row["depth"]].append((row, observed))
    if pending:
        raise ValueError("Incomplete draft profile")

    summaries = []
    for (workload, k, depth), group in sorted(groups.items()):
        calibration = AcceptanceCalibration()
        for row, observed in group:
            # Cap at available target evidence before counting the first rejection.
            calibration.observe(k, observed, row["accepted_prefix_tokens"])
        positions = [
            {"position": i, "reached": reached, "accepted": accepted,
             "acceptance": accepted / reached if reached else None}
            for i, (reached, accepted) in enumerate(calibration.counts(k), 1)
        ]
        summaries.append({
            "workload": workload, "effective_depth": k, "requested_depth": depth,
            "contexts": len(group), "conditional_positions": positions,
            "median_first_call_seconds": _median_nonnegative(r["first_call_seconds"] for r, _ in group),
            "median_warm_seconds": _median_nonnegative(r["median_seconds"] for r, _ in group),
        })
    return summaries


def _pair_stats(pairs):
    """Use exactly the same eligible request pairs for both timing reductions."""
    usable = [p for p in pairs if p["cpu_over_npu_warm_ratio"] is not None]
    ratios = [p["cpu_over_npu_warm_ratio"] for p in usable]
    matches = sum(p["token_parity"] for p in pairs)
    summed_ratio = None
    if usable:
        # Exact rational reduction avoids overflow and subnormal rounding
        # before the final representable floating-point ratio is formed.
        cpu = sum((Fraction(p["cpu_warm_seconds"]) for p in usable), Fraction())
        npu = sum((Fraction(p["npu_warm_seconds"]) for p in usable), Fraction())
        try:
            candidate = float(cpu / npu)
        except OverflowError:
            candidate = None
        if candidate is not None and isfinite(candidate) and candidate > 0:
            summed_ratio = candidate
    return {"matched_requests": len(pairs), "identical_proposals": matches,
            "divergent_proposals": len(pairs) - matches,
            "usable_timing_pairs": len(ratios),
            "identical_proposals_without_ratio": matches - len(ratios),
            "median_cpu_over_npu_warm_ratio": _median_nonnegative(ratios) if ratios else None,
            "summed_cpu_over_npu_warm_ratio": summed_ratio,
            "npu_faster_pairs": sum(r > 1 for r in ratios),
            "cpu_faster_pairs": sum(r < 1 for r in ratios),
            "equal_timing_pairs": sum(r == 1 for r in ratios)}


def _paired_devices(results, manifest):
    """Compare validated rows by request identity, never by list order.

    Timing ratios are CPU/NPU warm host medians for identical proposals only.
    A zero or unrepresentable ratio supplies no usable timing evidence.
    """
    if set(results) != {"CPU", "NPU"}:
        return None

    def index(rows):
        return {(r["case"], r["offset"], r["depth"]): r for r in rows}

    cpu = index(results["CPU"]["rows"])
    npu = index(results["NPU"]["rows"])
    pairs = []
    workloads = {case.id: case.workload for case in manifest.cases}
    for key in sorted(cpu):
        a, b = cpu[key], npu[key]
        parity = a["proposal"] == b["proposal"]
        ratio = None
        if parity and a["median_seconds"] > 0 and b["median_seconds"] > 0:
            candidate = a["median_seconds"] / b["median_seconds"]
            if isfinite(candidate) and candidate > 0:
                ratio = candidate
        pairs.append({"case": key[0], "offset": key[1], "depth": key[2],
                      "effective_depth": a["effective_depth"], "workload": workloads[key[0]],
                      "token_parity": parity,
                      "cpu_warm_seconds": a["median_seconds"],
                      "npu_warm_seconds": b["median_seconds"],
                      "cpu_over_npu_warm_ratio": ratio})
    grouped = defaultdict(list)
    for pair in pairs:
        grouped[pair["workload"], pair["effective_depth"], pair["depth"]].append(pair)
    groups = [
        {"workload": workload, "effective_depth": effective, "requested_depth": requested,
         **_pair_stats(rows)}
        for (workload, effective, requested), rows in sorted(grouped.items())
    ]
    return {"timing_scope": "requested CPU/NPU host warm medians; identical proposals only",
            **_pair_stats(pairs), "groups": groups, "pairs": pairs}


def summarize(raw: bytes, manifest) -> dict:
    """Check the input evidence used here, without loading models or runtimes."""
    report = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    if (type(report) is not dict or type(report.get("schema_version")) is not int
            or report["schema_version"] != 1 or report.get("type") != "matched_draft_profile"
            or report.get("status") != "ok" or report.get("export_identity_rechecked") is not True
            or report.get("execution_verified") is not False
            or report.get("timing_scope") != _TIMING_SCOPE
            or report.get("manifest_sha256") != manifest.source_sha256
            or report.get("tokenizer_sha256") != manifest.tokenizer_sha256
            or report.get("trace_provenance") != manifest.provenance):
        raise ValueError("Expected successful profile matching the exact manifest")
    try:
        config = report["config"]
        export = report["export_identity"]["sha256"]
        if (not re.fullmatch("[0-9a-f]{64}", export)
                or config.get("expected_export_sha256") not in (None, export)
                or not isinstance(report["model_revision"], str)
                or not report["model_revision"].strip()
                or config["model_revision"] != report["model_revision"]):
            raise ValueError("Inconsistent export identity")
        devices, repeats = config["devices"], config["repeats"]
        results = report["results"]
        if (type(repeats) is not int or repeats < 1 or type(results) is not dict
                or type(devices) is not list or not devices or len(devices) != len(results)
                or any(d not in ("CPU", "NPU") for d in devices) or set(devices) != set(results)):
            raise ValueError("Invalid devices or repeats")
        expected = _requests(manifest, config)
        load_times = {d: results[d]["pipeline_load_seconds"] for d in devices}
        if any(type(t) not in (int, float) or not isfinite(t) or t < 0
               for t in load_times.values()):
            raise ValueError("Invalid pipeline construction timing")
        summaries = {d: _summarize_device(manifest, results[d]["rows"], expected, repeats)
                     for d in devices}
        consistency = {d: depth_consistency(results[d]["rows"]) for d in devices}
        paired = _paired_devices(results, manifest)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed draft profile") from exc

    return {
        "schema_version": 1, "type": "offline_draft_profile_summary",
        "profile_sha256": sha256(raw).hexdigest(), "manifest_sha256": manifest.source_sha256,
        "trace_provenance": manifest.provenance, "tokenizer_sha256": manifest.tokenizer_sha256,
        "model_revision": report["model_revision"], "model_revision_verified": False,
        "export_sha256": export, "execution_verified": False,
        "timing_scope": report["timing_scope"],
        "pipeline_load_seconds": load_times,
        "results": summaries, "paired_devices": paired,
        "depth_consistency": consistency,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = load_manifest(args.manifest.read_bytes())
        result = summarize(args.profile.read_bytes(), manifest)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
