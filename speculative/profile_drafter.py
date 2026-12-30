"""Matched full-prefix draft profiling against a pinned offline greedy trace.

Timing is host wall-clock; requested devices do not establish silicon execution.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import importlib.metadata
import json
from math import isfinite
from pathlib import Path
import platform
import random
import statistics
import time

from benchmarks.npu_probe import device_matches
from speculative.export_identity import fingerprint_export
from speculative.ov_drafter import load_drafter, require_same_tokenizer
from speculative.trace_manifest import load_manifest


def _elapsed_seconds(start, end):
    """Reject invalid clock intervals outside the measured operation."""
    try:
        if any(type(value) not in (int, float) or not isfinite(value)
               for value in (start, end)):
            raise ValueError("Invalid clock sample")
        elapsed = end - start
        if not isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid clock interval")
    except (TypeError, OverflowError) as exc:
        raise ValueError("Invalid clock interval") from exc
    return elapsed


def warm_sample_median(samples):
    """Retain finite legacy medians, avoiding overflow in even-sized samples."""
    result = statistics.median(samples)
    if isfinite(result):
        return result
    # Finite, nonnegative inputs have a representable midpoint even when
    # adding the middle pair would overflow. Keep the legacy finite result
    # for compatibility with existing schema-v1 profiles.
    ordered = sorted(samples)
    mid = len(ordered) // 2
    return float((Fraction(ordered[mid - 1]) + Fraction(ordered[mid])) / 2)


def depth_consistency(rows):
    """Compare observed proposal prefixes at matched committed contexts.

    This is a finite-sample diagnostic, not proof of depth invariance.
    Equal-effective-depth requests are tracked separately as clipping controls.
    Input rows have already passed proposal length, EOS and token validation.
    """
    from itertools import combinations

    groups = {}
    for row in rows:
        key = (row["case"], row["offset"])
        groups.setdefault(key, []).append(row)
    pairs = []
    for (case, offset), group in sorted(groups.items()):
        ordered = sorted(group, key=lambda row: (row["effective_depth"], row["depth"]))
        for short, long in combinations(ordered, 2):
            a, b = short["proposal"], long["proposal"]
            # Valid early stops must end in EOS, so a shorter matching
            # sequence ending in EOS cannot be extended by a valid proposal.
            mismatch = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
            same_effective = short["effective_depth"] == long["effective_depth"]
            if mismatch is None and (len(a) > len(b) or (same_effective and len(a) != len(b))):
                mismatch = min(len(a), len(b))
            pairs.append({
                "case": case, "offset": offset,
                "short_requested_depth": short["depth"],
                "long_requested_depth": long["depth"],
                "short_effective_depth": short["effective_depth"],
                "long_effective_depth": long["effective_depth"],
                "same_effective_depth": same_effective,
                "compared_tokens": min(len(a), len(b)),
                "first_mismatch_index": mismatch,
                "prefix_match": mismatch is None,
            })
    distinct = [p for p in pairs if not p["same_effective_depth"]]
    clipped = [p for p in pairs if p["same_effective_depth"]]
    failures = sum(not p["prefix_match"] for p in distinct)
    clipping_failures = sum(not p["prefix_match"] for p in clipped)
    return {
        "status": ("mismatch" if failures or clipping_failures else
                   "no_mismatch_observed" if distinct else "insufficient_cross_depth_coverage"),
        "cross_depth_pairs": len(distinct),
        "cross_depth_mismatches": failures,
        "equal_effective_depth_pairs": len(clipped),
        "equal_effective_depth_mismatches": clipping_failures,
        "pairs": pairs,
    }


def profile(manifest, factory, *, devices, depths, offsets, repeats, warmup,
            seed=42, clock=time.perf_counter):
    """Match exact prefixes and budgets across devices; keep all samples."""
    devices, depths, offsets = tuple(devices), tuple(depths), tuple(offsets)
    if (not devices or len(set(devices)) != len(devices)
            or any(d not in ("CPU", "NPU") for d in devices)
            or not depths or len(set(depths)) != len(depths)
            or any(type(d) is not int or d < 1 for d in depths)
            or not offsets or len(set(offsets)) != len(offsets)
            or any(type(o) is not int or o < 0 for o in offsets)
            or type(repeats) is not int or repeats < 1
            or type(warmup) is not int or warmup < 0):
        raise ValueError("Invalid profiling configuration")
    cases = []
    for case in manifest.cases:
        for offset in offsets:
            if offset >= len(case.continuation):
                continue
            prefix = case.prompt + case.continuation[:offset]
            remaining = min(case.max_new_tokens - offset,
                            manifest.context_limit - len(prefix))
            for depth in depths:
                k = min(depth, remaining - 1)
                if k > 0:
                    cases.append((case, offset, prefix, remaining, depth, k))
    if not cases:
        raise ValueError("No positive draft requests in the trace")

    rng = random.Random(seed)
    order = list(devices)
    rng.shuffle(order)
    results = {}
    for device in order:
        start = clock()
        draft = factory(device)
        load_seconds = _elapsed_seconds(start, clock())
        # Run devices sequentially, avoiding intentionally concurrent loads.
        rows = []
        indices = list(range(len(cases)))
        # Identical case order for every device, independently of device order.
        random.Random(seed).shuffle(indices)
        for index in indices:
            case, offset, prefix, remaining, depth, k = cases[index]

            def invoke():
                start = clock()
                tokens = draft.propose(prefix, depth, remaining)
                elapsed = _elapsed_seconds(start, clock())
                if (type(tokens) is not tuple or not 1 <= len(tokens) <= k
                        or any(type(t) is not int or not 0 <= t < manifest.vocab_size
                               for t in tokens)
                        or manifest.eos in tokens[:-1]
                        or (len(tokens) < k and tokens[-1] != manifest.eos)):
                    raise RuntimeError("Invalid proposal")
                return tokens, elapsed

            first, first_seconds = invoke()
            for _ in range(warmup):
                tokens, _ = invoke()
                if tokens != first:
                    raise RuntimeError("Non-deterministic greedy proposal")
            samples = []
            for _ in range(repeats):
                tokens, elapsed = invoke()
                if tokens != first:
                    raise RuntimeError("Non-deterministic greedy proposal")
                samples.append(elapsed)
            warm_median = warm_sample_median(samples)
            accepted = 0
            for proposed, expected in zip(first, case.continuation[offset:]):
                if proposed != expected:
                    break
                accepted += 1
            rows.append({"case": case.id, "offset": offset, "prefix_tokens": len(prefix),
                         "depth": depth, "effective_depth": k, "remaining": remaining,
                         "proposal": list(first), "accepted_prefix_tokens": accepted,
                         "first_call_seconds": first_seconds, "sample_seconds": samples,
                         "median_seconds": warm_median})
        results[device] = {"pipeline_load_seconds": load_seconds, "rows": rows,
                           "depth_consistency": depth_consistency(rows)}
        del draft
    comparisons = []
    if len(devices) == 2:
        left, right = (results[d]["rows"] for d in devices)
        for a, b in zip(left, right):
            comparisons.append({"case": a["case"], "offset": a["offset"],
                                "depth": a["depth"], "token_parity": a["proposal"] == b["proposal"]})
    return {"device_order": order, "results": results, "comparisons": comparisons,
            "execution_verified": False,
            "timing_scope": "host wall-clock, full-prefix proposal; no DRAM counters"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--expected-export-sha256", help="Expected canonical export fingerprint")
    parser.add_argument("--target-tokenizer", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", choices=("CPU", "NPU"), default=["CPU", "NPU"])
    parser.add_argument("--depths", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--offsets", nargs="+", type=int, default=[0, 8, 32])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    if args.output.resolve().is_relative_to(args.model.resolve()):
        parser.error("Output must be outside the immutable model directory")
    report = {"schema_version": 1, "type": "matched_draft_profile",
              "status": "error", "execution_verified": False,
              "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "kernel": platform.release(), "architecture": platform.machine(),
              "model_revision": args.model_revision,
              "model_revision_verified": False,
              "config": {k: v for k, v in vars(args).items()
                         if k not in ("manifest", "model", "target_tokenizer", "output")}}
    try:
        manifest = load_manifest(args.manifest.read_bytes())
        fingerprint = require_same_tokenizer(args.model / "tokenizer.json", args.target_tokenizer)
        if fingerprint != manifest.tokenizer_sha256:
            raise ValueError("Tokenizer does not match manifest")
        report.update(manifest_sha256=manifest.source_sha256,
                      trace_provenance=manifest.provenance, tokenizer_sha256=fingerprint)
        report["packages"] = {name: importlib.metadata.version(name)
                              for name in ("openvino", "openvino-genai", "numpy")}
        import openvino as ov
        report["available_devices"] = [str(d) for d in ov.Core().available_devices]
        for device in args.devices:
            if not any(device_matches(device, actual) for actual in report["available_devices"]):
                raise RuntimeError(f"Requested device unavailable: {device}")

        identity = fingerprint_export(args.model)
        report["export_identity"] = identity
        report["export_identity_rechecked"] = False
        if (args.expected_export_sha256 is not None
                and args.expected_export_sha256 != identity["sha256"]):
            raise ValueError("Export fingerprint does not match expected identity")

        def factory(device):
            if require_same_tokenizer(args.model / "tokenizer.json", args.target_tokenizer) != fingerprint:
                raise ValueError("Tokenizer changed during profiling")
            return load_drafter(args.model, args.target_tokenizer, device=device,
                                vocab_size=manifest.vocab_size,
                                context_limit=manifest.context_limit, eos=manifest.eos)

        report.update(profile(manifest, factory, devices=args.devices, depths=args.depths,
                              offsets=args.offsets, repeats=args.repeats, warmup=args.warmup,
                              seed=args.seed))
        if fingerprint_export(args.model) != identity:
            raise RuntimeError("Export changed during profiling")
        report["export_identity_rechecked"] = True
        report["status"] = "ok"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return 0 if report["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
