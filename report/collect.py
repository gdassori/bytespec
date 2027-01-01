"""Extract publishable measurements from private benchmark job logs.

Only numbers and identifiers selected below leave this module. Logs, telemetry,
token streams and host details are discarded.
"""
import argparse
import base64
import binascii
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from statistics import median

# Raise this after changing the extracted fields. Older records are then rebuilt
# for as long as their logs exist.
EXTRACTOR = 2
REPOSITORY = "gdassori/bytespec-bench"
WORKFLOW = "thinkpad.yml"
MAX_ARCHIVE_BYTES = 4 * 1024 * 1024
MAX_RAW_BYTES = 8 * 1024 * 1024
DECODE_MODES = {"intel-decode", "native-mtp-decode", "kv-match"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
HEADER = re.compile(r"BYTESPEC_EVIDENCE_HEADER (\{.*\})\s*$")
CHUNK = re.compile(r"BYTESPEC_EVIDENCE_CHUNK (\d+) ([A-Za-z0-9+/=]+)\s*$")


class EvidenceError(ValueError):
    """The log does not hold one complete, intact evidence archive."""


def name(value):
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise EvidenceError("Unexpected identifier")
    return value


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise EvidenceError("Unexpected number")
    return value


def ms(ns):
    return round(number(ns) / 1e6, 4)


def unpack(log):
    """Return the verified archive members and the archive digest."""
    header, chunks = None, {}
    for line in log.splitlines():
        if match := HEADER.search(line):
            if header is not None:
                raise EvidenceError("Repeated evidence header")
            header = json.loads(match[1])
        elif match := CHUNK.search(line):
            if int(match[1]) in chunks:
                raise EvidenceError("Repeated evidence chunk")
            chunks[int(match[1])] = match[2]
    if header is None or header.get("format") != "zip-base64-v1":
        raise EvidenceError("No supported evidence header")
    if set(chunks) != set(range(header["chunks"])):
        raise EvidenceError("Incomplete evidence chunks")
    try:
        data = base64.b64decode("".join(chunks[i] for i in range(len(chunks))), validate=True)
    except binascii.Error as error:
        raise EvidenceError("Invalid evidence encoding") from error
    if (len(data) > MAX_ARCHIVE_BYTES or len(data) != header["bytes"]
            or hashlib.sha256(data).hexdigest() != header["sha256"]):
        raise EvidenceError("Evidence archive digest mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if (sum(e.file_size for e in entries) > MAX_RAW_BYTES
                or sorted(e.filename for e in entries) != sorted(f["name"] for f in header["files"])):
            raise EvidenceError("Unexpected evidence members")
        members = {e.filename: archive.read(e) for e in entries}
    for entry in header["files"]:
        content = members[entry["name"]]
        if len(content) != entry["size"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise EvidenceError("Evidence member digest mismatch")
    return members, header["sha256"]


def rate(trial):
    """Check the recorded rate against its own token count and duration."""
    if not number(trial["elapsed_ns"]):
        raise EvidenceError("Empty trial duration")
    value = len(trial["tokens"]) * 1e9 / trial["elapsed_ns"]
    if not math.isclose(value, trial["tok_s"], rel_tol=1e-6):
        raise EvidenceError("Inconsistent token rate")
    return round(value, 5)


def speculation(trials):
    """Summarize proposals and host phases for the timed trials of one arm."""
    counts = {(len(t["blocks"]), sum(len(b["proposals"]) for b in t["blocks"]),
               sum(b["committed"] - 1 for b in t["blocks"])) for t in trials}
    if len(counts) != 1:
        # Trials of different prompts need separate arms before they can share a median.
        raise EvidenceError("Speculation counts differ between trials")
    blocks_count, proposals, accepted = counts.pop()
    phases = []
    for trial in trials:
        blocks, count = trial["blocks"], len(trial["blocks"])
        total = number(trial["elapsed_ns"])
        row = {
            "verify": sum(trial["queue_ns"][:count]),
            "draft": sum(b["draft_wall_ns"] for b in blocks),
            "cache": sum(b["prime_wall_ns"] for b in blocks),
            # The first MTP sessions did not time input preparation separately.
            "input": sum(b.get("gather_ns", 0) for b in blocks),
            "serial": sum(trial["step_ns"][count:]),
        }
        row["other"] = max(0, total - sum(row.values()))
        phases.append((total, row))
    # The two central trials by duration add up to a total. Separate medians do not.
    phases.sort(key=lambda item: item[0])
    middle = phases[(len(phases) - 1) // 2:len(phases) // 2 + 1]
    return {
        "blocks": blocks_count,
        "proposals": proposals,
        "accepted": accepted,
        "verify_ms_per_block": round(median(
            row["verify"] / len(t["blocks"]) for (_, row), t in
            zip(phases, sorted(trials, key=lambda t: t["elapsed_ns"]))) / 1e6, 4),
        "phases_ms": {key: ms(sum(row[key] for _, row in middle) / len(middle)) for key in middle[0][1]},
    }


def panel(trials, default="serial"):
    arms = {}
    for trial in trials:
        arms.setdefault(name(trial.get("arm", default)), []).append(trial)
    result = {}
    for arm, rows in arms.items():
        result[arm] = {"tok_s": [rate(t) for t in rows]}
        if all(t.get("blocks") and "draft_wall_ns" in t["blocks"][0] for t in rows):
            result[arm].update(speculation(rows))
    return result


def panels(files):
    """Collect free-running generations. Replays with known tokens are left out."""
    result = {}
    decode = files.get("decode.json", {})
    for arm in ("target", "verified"):
        if isinstance(decode.get(arm), dict):
            result.setdefault("decode", {})[arm] = {"tok_s": [rate(decode[arm])]}
    if decode.get("trials"):
        result["decode"] = panel(decode["trials"])
        # The session can append exploratory trials after its matched comparison.
        matched = files.get("native-decode.json", {}).get("performance", {}).get("tok_s")
        if isinstance(matched, dict):
            result["decode"] = {name(a): {"tok_s": [round(number(v), 5) for v in values]}
                                for a, values in matched.items()}
    if isinstance(files.get("kv-greedy.json"), list):
        result["kv_greedy"] = panel(files["kv-greedy.json"], "fp16")
    if "lookup4.json" in files:
        result["lookup"] = panel(files["lookup4.json"]["trials"])
    mtp = files.get("mtp4.json", {})
    if "trials" in mtp:
        result["mtp"] = panel(mtp["trials"])
    for key, value in mtp.items():
        if isinstance(value, dict) and isinstance(value.get("trials"), list):
            result["mtp_" + name(key)] = panel(value["trials"])
    return result


def kernels(files):
    """Median GPU milliseconds per verification block for each kernel."""
    mtp = files.get("mtp4.json", {})
    frequency = files.get("native-decode.json", {}).get("frequency_hz")
    result = {}
    for source, label in (("profiles", "forward"), ("mirror_profiles", "reverse")):
        for arm, profile in mtp.get(source, {}).items():
            samples = [s["ticks"] for s in profile["samples"]]
            if not samples or not number(frequency):
                raise EvidenceError("Empty kernel profile or missing clock frequency")
            result.setdefault(name(arm), {})[label] = {
                name(k): round(median(number(s[k]) for s in samples) * 1e3 / frequency, 4)
                for k in samples[0]}
    return result


def memory(files):
    """Packed weight sizes, and the largest drop in available memory during the session."""
    session, mtp = files["native-decode.json"], files.get("mtp4.json", {})
    target = mtp.get("matrix_bytes") or files.get("decode.json", {}).get("weight_bytes")
    sizes = {"target_weights": target, "draft_weights": mtp.get("weight_bytes"),
             "signed_copies": mtp.get("signed_bytes")}
    result = {k: int(number(v)) for k, v in sizes.items() if v is not None}
    available = [number(s["mem_available_kib"]) for s in session.get("samples", [])
                 if s.get("mem_available_kib") is not None]
    if available and session.get("mem_available_kib") is not None:
        result["peak_use"] = int(max(0, number(session["mem_available_kib"]) - min(available)) * 1024)
    return result


def extract(log, run):
    members, digest = unpack(log)
    files = {k: json.loads(v) for k, v in members.items() if k.endswith(".json")}
    request, session = files["request.json"], files.get("native-decode.json", {})
    record = {
        "extractor": EXTRACTOR,
        "run_id": int(run["id"]),
        "attempt": int(run["run_attempt"]),
        "created_at": re.fullmatch(r"[0-9T:-]+Z", run["created_at"])[0],
        "evidence_sha256": digest,
        "mode": name(request["mode"]),
        "request_id": name(request["request_id"]),
        "source_revision": re.fullmatch(r"[0-9a-f]{40}", files["approved.json"]["source_revision"])[0],
        "panels": {},
        "kernels_ms": {},
        "memory_bytes": {},
    }
    if record["mode"] in DECODE_MODES and session.get("status") == "ok":
        if str(session.get("run_id")) != str(run["id"]):
            raise EvidenceError("Evidence belongs to another run")
        record["panels"] = panels(files)
        record["kernels_ms"] = kernels(files)
        record["memory_bytes"] = memory(files)
    return record


def api(path, *options):
    return subprocess.run(["gh", "api", *options, path], check=True, capture_output=True).stdout


def runs(repository):
    path = f"repos/{repository}/actions/workflows/{WORKFLOW}/runs?status=success&per_page=100"
    output = api(path, "--paginate", "--jq", ".workflow_runs[] | {id, run_attempt, created_at}")
    return [json.loads(line) for line in output.decode().splitlines()]


def job_log(repository, run):
    jobs = json.loads(api(f"repos/{repository}/actions/runs/{run['id']}/jobs"))["jobs"]
    if len(jobs) != 1:
        raise EvidenceError("Expected one benchmark job")
    # Job logs contain color codes, which gh 2.97 and later refuses to print without this flag.
    return api(f"repos/{repository}/actions/jobs/{jobs[0]['id']}/logs",
               "--allow-escape-sequences").decode("utf-8", "replace")


def current(path, run):
    if not path.is_file():
        return False
    record = json.loads(path.read_text(encoding="utf-8"))
    return record["extractor"] >= EXTRACTOR and record["attempt"] == run["run_attempt"]


def collect(records, repository=REPOSITORY):
    records.mkdir(parents=True, exist_ok=True)
    added = failed = 0
    for run in runs(repository):
        path = records / f"{int(run['id'])}.json"
        if current(path, run):
            continue
        try:
            record = extract(job_log(repository, run), run)
        except (EvidenceError, KeyError, TypeError, IndexError, ValueError, AttributeError,
                zipfile.BadZipFile, subprocess.CalledProcessError) as error:
            # Keep the other runs moving and never echo private log content.
            print(f"::warning::Run {run['id']} was not imported ({type(error).__name__})")
            failed += 1
            continue
        if record["mode"] in DECODE_MODES and not record["panels"]:
            print(f"::warning::Run {run['id']} has no recognized token rates")
        path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        added += 1
    print(f"{added} records written, {failed} runs not imported")
    return added, failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--repository", default=REPOSITORY)
    args = parser.parse_args()
    try:
        collect(args.records, args.repository)
    except subprocess.CalledProcessError:
        sys.exit("Cannot list the benchmark runs. Check the read-only Actions token.")
