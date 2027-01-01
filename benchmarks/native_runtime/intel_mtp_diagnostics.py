"""Diagnose reached MTP proposals in already validated private Intel evidence.

This is not a session validator or an alternative decoder. Teacher predictions
are retrospective and must never enter a timed causal rollout.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

EMISSIONS = 64
VOCAB = 248320
ARMS = {"triple": dict.fromkeys(("base", "tile", "compact", "both", "extended", "signed", "planes",
                                "down2", "gu2", "block", "experts2", "fused3", "siblings", "planes2", "fixed", "down4",
                                "selective", "selective4", "qkv_planes", "qkv_tile", "gu2_block", "qkv_quad", "qkv_delta",
                                "qkv_reads", "mixer_reads", "delta_mixer"), 3),
        "norm": {"qkv_planes": 3, "qkv_global": 3},
        "correction": {"both": 3, "corrected": 3},
        "delta4": {"op9": 4, "delta16": 4},
        "matched": {"both": 3, "quad_both": 4}}


def _tokens(values, count):
    if (not isinstance(values, list) or len(values) != count or
            any(type(v) is not int or not 0 <= v < VOCAB for v in values)):
        raise ValueError("Invalid token vector")
    return values


def _signature(record, tokens, teacher, width):
    if _tokens(record["tokens"], EMISSIONS) != tokens:
        raise ValueError("Changed greedy continuation")
    signature, cursor = [], 0
    for block in record["blocks"]:
        proposals = _tokens(block["proposals"], width - 1)
        winners = _tokens(block["winners"], width)
        n = next((j + 1 for j, p in enumerate(proposals) if p != winners[j]), width)
        if (type(block["cursor"]) is not int or block["cursor"] != cursor or
                cursor + width > EMISSIONS or type(block["committed"]) is not int or
                block["committed"] != n or winners[:n] != tokens[cursor:cursor + n] or
                proposals[0] != teacher[cursor]):
            raise ValueError("Invalid causal prefix or teacher alignment")
        signature.append((cursor, proposals, winners, n))
        cursor += n
    if not signature or not 0 <= EMISSIONS - cursor < width:
        raise ValueError("Missing full verification blocks")
    return signature


def summarize(data, section, arm):
    """Return aggregate counts and measured synchronous draft queue times, without token IDs."""
    width = ARMS[section].get(arm)
    norm = data["method"] == "causal_mtp3_qkv_norm_fp16"
    if section == "norm":
        if not norm or width is None:
            raise ValueError("Unsupported MTP experiment")
    elif width is None or not (data["method"] == "causal_mtp3_grouped_fp16" or
                             (data["method"] in ("causal_mtp3_verifier_fp16", "causal_mtp3_tail_fp16",
                                                 "causal_mtp3_siblings_fp16", "causal_mtp3_stacked_fp16",
                                                 "causal_mtp3_fixed_fp16", "causal_mtp3_down4_fp16",
                                                 "causal_mtp3_selective_fp16", "causal_mtp3_qkv_fp16",
                                                 "causal_mtp3_gu2_block_fp16", "causal_mtp3_qkv_quad_fp16",
                                                 "causal_mtp3_qkv_norm_fp16", "causal_mtp3_qkv_delta_fp16",
                                                 "causal_mtp3_plane_reads_fp16", "causal_mtp3_delta_mixer_fp16")
                              and section == "triple")):
        raise ValueError("Unsupported MTP experiment")
    main = data["mtp"]
    tokens = _tokens(main["tokens"], EMISSIONS)
    teacher = _tokens(main["teacher"], EMISSIONS)
    selected = data[section]
    replay = selected["replays"][arm]
    if section == "norm" and arm == "qkv_global":
        teacher = _tokens(replay["teacher"], EMISSIONS)
    if (replay["teacher"] != teacher or replay["first_token"] != main["first_token"] or
            any(replay[k] != main[k] for k in ("state_sha256", "hidden_sha256"))):
        raise ValueError("Changed replay control")
    signature = _signature(replay, tokens, teacher, width)
    rows = [dict(position=j + 1, reached=0, discarded=0, both_correct=0,
                 causal_only=0, teacher_only=0, both_wrong=0, changed=0)
            for j in range(width - 1)]
    for cursor, proposals, _, n in signature:
        for j, proposal in enumerate(proposals):
            row = rows[j]
            if j >= n:
                # After the first rejection, the speculative context differs.
                row["discarded"] += 1
                continue
            row["reached"] += 1
            truth = tokens[cursor + j]
            reference = teacher[cursor + j]
            causal, clean = proposal == truth, reference == truth
            key = ("both_correct" if clean else "causal_only") if causal else (
                "teacher_only" if clean else "both_wrong")
            row[key] += 1
            row["changed"] += proposal != reference
    trials = [t for t in selected["trials"] if t["arm"] == arm]
    if len(trials) != 8:
        raise ValueError("Expected eight timed trials")
    totals, wastes = [], []
    for trial in trials:
        if (trial["first_token"] != main["first_token"] or
                _signature(trial, tokens, teacher, width) != signature):
            raise ValueError("Timed rollout differs from replay")
        total, wasted = [0] * (width - 1), [0] * (width - 1)
        for block, (_, _, _, n) in zip(trial["blocks"], signature, strict=True):
            durations = block["predict_ns"]
            if (not isinstance(durations, list) or len(durations) != width - 1 or
                    any(type(v) is not int or v <= 0 for v in durations)):
                raise ValueError("Invalid proposal timing")
            for j, ns in enumerate(durations):
                total[j] += ns
                if j >= n:
                    wasted[j] += ns
        totals.append(total)
        wastes.append(wasted)
    # Count one rollout. Timed repetitions must agree with it and do not
    # supply additional independent observations of proposal quality.
    blocks = len(signature)
    generated = blocks * (width - 1)
    accepted = 0
    for j, row in enumerate(rows):
        hits = row["both_correct"] + row["causal_only"]
        accepted += hits
        row["accepted"] = hits
        # Per-block rates include discarded slots. Conditional rates only
        # consider prefixes that survived all previous proposals.
        row["accepted_per_block"] = hits / blocks
        row["accepted_when_reached"] = hits / row["reached"] if row["reached"] else None
        row["median_predict_ns"] = median(t[j] for t in totals)
        row["median_discarded_predict_ns"] = median(t[j] for t in wastes)
    committed = blocks + accepted
    return dict(section=section, arm=arm, full_blocks=blocks, timed_trials=8,
                proposals=generated, accepted=accepted, draft_acceptance=accepted / generated,
                tokens_per_full_block=committed / blocks, serial_tokens=EMISSIONS - committed,
                positions=rows, median_total_predict_ns=median(map(sum, totals)),
                median_discarded_predict_ns=median(map(sum, wastes)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--sha256", required=True, help="Independently verified mtp4.json digest")
    parser.add_argument("--section", choices=ARMS, required=True)
    parser.add_argument("--arm", required=True)
    args = parser.parse_args()
    raw = args.evidence.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != args.sha256:
        parser.error("Evidence digest mismatch")
    report = summarize(json.loads(raw), args.section, args.arm)
    print(json.dumps(dict(evidence_sha256=digest, **report), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
