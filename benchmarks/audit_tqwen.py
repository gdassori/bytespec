"""Replay one reviewed T-Qwen4 comparison ZIP offline, without extracting files."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from benchmarks import thinkpad_session as hw
from benchmarks.tqwen import attribution, session, weights


MAX_SIZE = 20 * 1024**2


def audit(blob, pin):
    if len(blob) > MAX_SIZE or sha256(blob).hexdigest() != pin["zip_sha256"]:
        raise ValueError("Wrong archive size or digest")
    with ZipFile(BytesIO(blob)) as archive:
        if archive.namelist() != ["profile.json"]:
            raise ValueError("Expected exactly one profile.json")
        if archive.getinfo("profile.json").file_size > MAX_SIZE:
            raise ValueError("Profile too large")
        data = archive.read("profile.json")
    if sha256(data).hexdigest() != pin["profile_sha256"]:
        raise ValueError("Wrong profile digest")
    result = attribution.analyze_report(data)
    doc = json.loads(data)
    identity = ("git_revision", "run_id", "attempt", "binary_sha256")
    if (doc["type"] != "tqwen_cpu_u27_abba" or doc["runtime_revision"] != session.REVISION
            or any(doc[k] != pin[k] for k in identity)):
        raise ValueError("Unexpected comparison identity")
    if set(doc["files"]) != set(weights.PINS):
        raise ValueError("Unexpected weight set")
    for name, (digest, approx) in weights.PINS.items():
        file = doc["files"][name]
        if (file["sha256"] != digest or file["cache"] != "hit"
                or abs(file["bytes"] - approx) > 10_000_000):
            raise ValueError("Wrong cached weights")
    conditions = doc["conditions"]
    # Attribution has already checked the v2 policy and each AC/telemetry record.
    if (not conditions or doc["affinity"] != [6]
            or any(c.get("power_profile") != "performance" for c in conditions)):
        raise ValueError("Unexpected 255H comparison conditions")
    if doc["schema_version"] == 1:
        if (doc.get("start_below_c") != 80 or doc.get("stop_at_c") != 95
                or any(c.get("ac_online") is not True or type(c.get("cpu_max_c")) not in (int, float)
                       or not 0 < c["cpu_max_c"] < 95 for c in conditions)
                or conditions[0]["cpu_max_c"] >= 80):
            raise ValueError("Unexpected legacy 255H conditions")
    result.update(zip_sha256=pin["zip_sha256"], checks=len(conditions),
                  peak_c=hw.peak_temperature(conditions))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pin", type=Path, default=Path(__file__).with_name("tqwen_evidence.json"))
    args = parser.parse_args()
    pin = json.loads(args.pin.read_bytes())
    with args.archive.open("rb") as file:
        result = audit(file.read(MAX_SIZE + 1), pin)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Verified", json.dumps({k: v for k, v in result.items() if k != "modes"}))
    for mode, values in result["modes"].items():
        print("Mode", mode, values["plain_tokens_s"], values["measured_tokens"])
        for i, row in enumerate(values["by_raw_key"]):
            if i < 12 or row["family"] == "routed":
                print("Timing", mode, json.dumps(row, separators=(",", ":")))


if __name__ == "__main__":
    main()
