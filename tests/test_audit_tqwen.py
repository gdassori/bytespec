"""In-memory ZIP controls for the CPU comparison replay."""
from hashlib import sha256
from io import BytesIO
import json
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from benchmarks import audit_tqwen as replay
from benchmarks.tqwen import session, summary, weights
from test_tqwen_profile import comparison


def fixture():
    raw = comparison()
    return dict(type="tqwen_cpu_u27_abba", schema_version=1, status="ok", phase="complete",
                git_revision="a"*40, run_id="1", attempt="1", binary_sha256="b"*64,
                runtime_revision=session.REVISION, start_below_c=80, stop_at_c=95, affinity=[6],
                conditions=[dict(ac_online=True, power_profile="performance", cpu_max_c=60)],
                files={key: dict(sha256=digest, bytes=size, cache="hit")
                       for key, (digest, size) in weights.PINS.items()},
                raw=raw, summary=summary.compare_u27(raw))


def package(doc, name="profile.json"):
    data = json.dumps(doc).encode()
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr(name, data)
    blob = stream.getvalue()
    pin = {key: doc[key] for key in ("git_revision", "run_id", "attempt", "binary_sha256")}
    return blob, dict(pin, zip_sha256=sha256(blob).hexdigest(), profile_sha256=sha256(data).hexdigest())


class ReplayTests(unittest.TestCase):
    def test_resolve_both_modes(self):
        result = replay.audit(*package(fixture()))
        self.assertEqual(result["comparison"]["speedup"], 2)
        self.assertEqual(result["modes"]["cached"]["measured_tokens"], 20)
        self.assertEqual(result["peak_c"], 60)

    def test_v2_uses_telemetry_only_and_retains_power_validation(self):
        doc = dict(fixture(), schema_version=2, thermal_policy="cpu_telemetry_only",
                   start_below_c=None, stop_at_c=None)
        doc["conditions"][0]["cpu_max_c"] = None
        self.assertIsNone(replay.audit(*package(doc))["peak_c"])
        doc["conditions"].append(dict(doc["conditions"][0], cpu_max_c=98))
        self.assertEqual(replay.audit(*package(doc))["peak_c"], 98)
        for bad in (dict(schema_version=1), dict(stop_at_c=95), dict(conditions=[])):
            with self.subTest(change=bad), self.assertRaises(ValueError):
                replay.audit(*package(dict(doc, **bad)))
        doc["conditions"][-1]["ac_online"] = False
        with self.assertRaises(ValueError):
            replay.audit(*package(doc))

    def test_invalid_identity_digest_member_and_size(self):
        blob, pin = package(fixture())
        for key in pin:
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.audit(blob, dict(pin, **{key: "changed"}))
        with self.assertRaises(ValueError):
            replay.audit(*package(fixture(), "../profile.json"))
        with patch.object(replay, "MAX_SIZE", len(blob)-1), self.assertRaises(ValueError):
            replay.audit(blob, pin)

    def test_reject_broken_run_even_with_matching_hashes(self):
        for case in ("timing", "ac", "temperature", "files", "weights", "cpu"):
            doc = fixture()
            if case == "timing":
                doc["raw"]["passes"][2]["tokens"][0]["decode_ns"] += 1
            if case == "ac":
                doc["conditions"][0]["ac_online"] = False
            if case == "temperature":
                doc["conditions"][0]["cpu_max_c"] = 80
            if case == "files":
                doc["files"].clear()
            if case == "weights":
                doc["files"][weights.CORE]["sha256"] = "a"*64
            if case == "cpu":
                doc["affinity"] = [0, 1]
            with self.subTest(case=case), self.assertRaises(ValueError):
                replay.audit(*package(doc))
