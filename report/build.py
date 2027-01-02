"""Build the static benchmark report from extracted records and curated notes."""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
PUBLIC = "https://github.com/gdassori/bytespec"
PRIVATE = "https://github.com/gdassori/bytespec-bench"
FIELDS = {"pr", "runs", "title", "note", "panel", "arm", "control", "backend", "protocol",
          "milestone", "tok_s", "date", "public_run"}


def pull_request(revision):
    """Read the PR number and title from the merge commit that was measured."""
    result = subprocess.run(["git", "-C", str(ROOT), "show", "-s", "--format=%s%n%b", revision],
                            capture_output=True, text=True, check=False)
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    match = re.match(r"Merge pull request #(\d+) ", lines[0]) if lines else None
    return (int(match[1]), lines[1] if len(lines) > 1 else None) if match else (None, None)


def wins(arm, control):
    """Compare trials cycle by cycle when both arms have the same count."""
    if len(arm) != len(control) or len(arm) < 2:
        return None
    return [sum(a > b for a, b in zip(arm, control)), len(arm)]


def measured(note, record):
    panel = record["panels"][note["panel"]]
    arm = panel[note["arm"]]
    entry = {
        "date": record["created_at"],
        "tok_s": median(arm["tok_s"]),
        "samples": arm["tok_s"],
        "arm": note["arm"],
        "panel": [{"arm": k, "tok_s": median(v["tok_s"]), "samples": v["tok_s"],
                   "verify_ms": v.get("verify_ms_per_block")} for k, v in panel.items()],
        "verify_ms": arm.get("verify_ms_per_block"),
        "phases_ms": arm.get("phases_ms"),
        "speculation": {k: arm[k] for k in ("blocks", "proposals", "accepted") if k in arm} or None,
        "kernels_ms": record["kernels_ms"].get(note["arm"]),
        "memory_bytes": record.get("memory_bytes") or None,
        "revision": record["source_revision"],
        "evidence_sha256": record["evidence_sha256"],
    }
    if note.get("control"):
        control = panel[note["control"]]["tok_s"]
        entry["control"] = {"arm": note["control"], "tok_s": median(control),
                            "wins": wins(arm["tok_s"], control)}
    return entry


def automatic(record):
    """Describe a run that nobody has annotated yet by its fastest arm."""
    rates = {(p, a): median(v["tok_s"]) for p, arms in record["panels"].items() for a, v in arms.items()}
    panel, arm = max(rates, key=rates.get)
    number, title = pull_request(record["source_revision"])
    return {"pr": number, "runs": [record["run_id"]], "panel": panel, "arm": arm,
            "title": title or record["request_id"], "backend": "gpu",
            "protocol": "Automatic selection",
            "note": "Imported automatically. The fastest configuration is shown until this run is reviewed."}


def assemble(records, curated):
    entries, seen = [], set(map(int, curated["excluded"]))
    for note in curated["versions"]:
        if set(note) - FIELDS:
            raise ValueError(f"Unknown fields in the entry for PR {note.get('pr')}")
        seen.update(note["runs"])
        if "tok_s" in note:
            data = {"date": note["date"], "tok_s": note["tok_s"], "samples": []}
        elif note["runs"][-1] in records:
            data = measured(note, records[note["runs"][-1]])
        else:
            print(f"::warning::No record for run {note['runs'][-1]}")
            continue
        entries.append((note, data, True))
    for run, record in records.items():
        if run not in seen and record["panels"]:
            note = automatic(record)
            entries.append((note, measured(note, record), False))
    result = []
    for note, data, reviewed in entries:
        base = PUBLIC if note.get("public_run") else PRIVATE
        result.append({
            **data, "pr": note["pr"], "title": note["title"], "note": note["note"],
            "backend": note["backend"], "protocol": note["protocol"],
            "milestone": note.get("milestone"), "reviewed": reviewed,
            "code": f"{PUBLIC}/pull/{note['pr']}" if note["pr"] else None,
            "runs": [{"id": r, "url": f"{base}/actions/runs/{r}", "private": base == PRIVATE}
                     for r in note["runs"]],
        })
    return sorted(result, key=lambda e: e["date"])


def long_runs(curated):
    """Long prompt tests are entered by hand and never mixed with the 64-token series."""
    return [{**{k: v for k, v in r.items() if k != "run"},
             "code": f"{PUBLIC}/pull/{r['pr']}", "url": f"{PRIVATE}/actions/runs/{r['run']}"}
            for r in curated.get("long_runs", [])]


def other_engines(curated):
    """Results of other programs, entered by hand from their own benchmark output."""
    return [{**{k: v for k, v in r.items() if k != "run"}, "url": f"{PRIVATE}/actions/runs/{r['run']}"}
            for r in curated.get("other_engines", [])]


def engine_sizes(curated):
    """One session of the other programs on more prompt sizes and a chat, entered by hand."""
    sizes = curated.get("engine_sizes")
    if not sizes:
        return sizes
    # The ByteSpec cells are fixed numbers, so they name their own run and not the latest one.
    pr, = (r["pr"] for r in curated["long_runs"] if r["run"] == sizes["bytespec_run"])
    return {**{k: v for k, v in sizes.items() if k not in ("run", "bytespec_run")}, "bytespec_pr": pr,
            "url": f"{PRIVATE}/actions/runs/{sizes['run']}", "bytespec_url": f"{PRIVATE}/actions/runs/{sizes['bytespec_run']}"}


def build(records, output):
    loaded = {int(p.stem): json.loads(p.read_text(encoding="utf-8")) for p in records.glob("*.json")}
    curated = json.loads((ROOT / "versions.json").read_text(encoding="utf-8"))
    entries = assemble(loaded, curated)
    if not entries:
        raise ValueError("No measurements to publish")
    shutil.copytree(ROOT / "web", output, dirs_exist_ok=True)
    data = {"versions": entries, "long_runs": long_runs(curated), "other_engines": other_engines(curated),
            "engine_sizes": engine_sizes(curated)}
    (output / "data.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"{len(entries)} versions, latest {entries[-1]['tok_s']:.2f} tok/s")
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.records, args.output)
