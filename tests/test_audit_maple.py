"""Offline fixtures for the Maple artifact verifier. No measured timings."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import stdev
import tempfile
import unittest
from zipfile import ZipFile

from benchmarks import audit_maple as audit
from benchmarks import maple_session as m

IDENTITY = ("a" * 40, "321", "1")
UTC = "2026-01-01T00:00:00+00:00"


def fixture():
    revision, run_id, attempt = IDENTITY
    pins = {"llama.tar.gz": m.ARCHIVE_SHA, **{m.filename(v): h for v, h in m.MODELS.items()}}
    phases = ["preflight", *("fetch-" + name for name in pins)]
    runs = []
    for i, order in enumerate(m.PAIRS):
        for v in order:
            phases.append(f"round-{i}-{v}")
            speed = (10, 50, 20, 40)[i] if v == m.B else 10
            rows = [dict(model_filename=m.filename(v), n_threads=4, n_gpu_layers=0,
                         n_batch=512, n_ubatch=512, n_prompt=p, n_gen=g, n_depth=0,
                         build_commit=m.COMMIT[:8], backends="CPU", devices="auto", gpu_info="",
                         samples_ns=[(p + g) * 10**9 // speed] * m.REPEATS,
                         samples_ts=[speed] * m.REPEATS) for p, g in m.TESTS.values()]
            runs.append(dict(round=i, variant=v, raw=rows))
    return dict(type="maple_cpu", schema_version=1, status="ok", phase="complete", cpu="255H",
                affinity=list(range(4)), git_revision=revision, run_id=run_id, attempt=attempt,
                flags=m.bench_flags(4), llama_commit=m.COMMIT, release=m.RELEASE, model_source=m.SOURCE,
                files={k: dict(sha256=h, bytes=1024) for k, h in pins.items()},
                started_utc=UTC, ended_utc=UTC, start_below_c=80, stop_at_c=95,
                conditions=[dict(phase=p, ac_online=True, cpu_max_c=t, utc=UTC)
                            for p in phases for t in temperatures(p)],
                runs=runs, summary=m.summarize(runs, 4))


def temperatures(phase):
    if phase == "preflight":
        return (81, 74)
    if phase.startswith("fetch-"):
        return (81, 74, 85, 70)
    return (81, 74, 85)


class MapleAuditTests(unittest.TestCase):
    def test_single_core_requires_consistent_mask_flags_and_rows(self):
        report = dict(fixture(), schema_version=3, cpu_atom="6-13", flags=m.FLAGS.copy(),
                      available_cpus=list(range(16)), affinity=[6])
        for run in report["runs"]:
            for row in run["raw"]:
                row["n_threads"] = 1
        self.assertEqual(audit.audit(report, *IDENTITY)["threads"], 1)
        for invalid in (dict(affinity=[6, 8, 10, 12]), dict(flags=m.bench_flags(4)),
                        dict(schema_version=2), dict(affinity=[0])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                audit.audit(dict(report, **invalid), *IDENTITY)
        report["runs"][-1]["raw"][1]["n_threads"] = 4
        with self.assertRaises(ValueError):
            audit.audit(report, *IDENTITY)

    def test_v4_records_heat_without_cool_admission(self):
        report = dict(fixture(), schema_version=4, cpu_atom="6-13", flags=m.FLAGS.copy(),
                      available_cpus=list(range(16)), affinity=[6], cooldown_seconds=90,
                      thermal_policy="cpu_telemetry_only", start_below_c=None, stop_at_c=None)
        for run in report["runs"]:
            for row in run["raw"]:
                row["n_threads"] = 1
        report["conditions"].pop(0)  # One preflight observation.
        for sample in report["conditions"]:
            sample["cpu_max_c"] = None
        self.assertEqual(audit.audit(report, *IDENTITY)["threads"], 1)
        report["conditions"][-1]["cpu_max_c"] = 98
        guards = audit.audit(report, *IDENTITY)["guarded_commands"]
        self.assertEqual(guards[report["conditions"][-1]["phase"]]["peak_observed_c"], 98)
        for bad in (dict(schema_version=3), dict(stop_at_c=95),
                    dict(conditions=report["conditions"][:-2])):
            with self.subTest(change=list(bad)), self.assertRaises(ValueError):
                audit.audit(dict(report, **bad), *IDENTITY)
        report["conditions"][-1]["ac_online"] = None
        with self.assertRaises(ValueError):
            audit.audit(report, *IDENTITY)

    def test_efficiency_core_provenance(self):
        report = dict(fixture(), schema_version=2, cpu_atom="6-15",
                      available_cpus=list(range(16)), affinity=[6, 8, 10, 12])
        self.assertEqual(audit.audit(report, *IDENTITY)["affinity"], [6, 8, 10, 12])
        for key, value in (("cpu_atom", "0-5"), ("affinity", [6, 8, 10, 13]),
                           ("available_cpus", [6, 8, 10]), ("schema_version", 1),
                           ("schema_version", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.audit(dict(report, **{key: value}), *IDENTITY)

    def test_zip_through_paired_dispersion(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "artifact.zip"
            with ZipFile(path, "w") as z:
                z.writestr("maple.json", json.dumps(fixture()))
            report = audit.read_artifact(path, sha256(path.read_bytes()).hexdigest())
            result = audit.audit(report, *IDENTITY)
            with self.assertRaises(ValueError):
                audit.read_artifact(path, "f" * 64)
        for test in result["tests"].values():
            self.assertEqual(test["ratio_by_order"], {"AB": 1.5, "BA": 4.5})
            self.assertEqual(test["sd_ratio"], stdev([1, 5, 2, 4]))
            self.assertEqual(test["sd_round_tokens_per_s"][m.A], 0)
        self.assertEqual(result["guarded_commands"]["round-0-TQ1_0"],
                         dict(start_c=74, cooldown_polls=1, peak_observed_c=85))

    def test_unexpected_zip_or_ambiguous_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "artifact.zip"
            for name, data in [("../maple.json", "{}"), ("maple.json", '{"a":1,"a":2}'),
                               ("maple.json", '{"value":NaN}')]:
                with ZipFile(path, "w") as z:
                    z.writestr(name, data)
                with self.assertRaises(ValueError):
                    audit.read_artifact(path, sha256(path.read_bytes()).hexdigest())

    def test_identity_status_and_pins(self):
        for key, value in [("attempt", "2"), ("git_revision", "0" * 40), ("run_id", "1"),
                           ("status", "deferred"), ("phase", "preflight"), ("cpu", "other"),
                           ("flags", []), ("affinity", [0] * 8), ("llama_commit", "b" * 40),
                           ("start_below_c", 90), ("stop_at_c", 99)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.audit(dict(fixture(), **{key: value}), *IDENTITY)
        report = fixture()
        report["files"][m.filename(m.A)]["sha256"] = m.MODELS[m.B]
        with self.assertRaises(ValueError):
            audit.audit(report, *IDENTITY)

    def test_bad_guard_trace(self):
        for key, value in [("ac_online", 1), ("cpu_max_c", None), ("cpu_max_c", 95),
                           ("utc", "2027-01-01T00:00:00+00:00"), ("phase", "unexpected")]:
            report = fixture()
            report["conditions"][6][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.audit(report, *IDENTITY)
        report = fixture()
        report["conditions"][-2]["cpu_max_c"] = 80
        report["conditions"][-1]["cpu_max_c"] = 75
        with self.assertRaises(ValueError):
            audit.audit(report, *IDENTITY)

    def test_reject_tampered_or_incomplete_measurements(self):
        for change in (lambda r: r["runs"].pop(),
                       lambda r: r["runs"][0].update(round=False),
                       lambda r: r["summary"]["pp512"].update(median_ratio=9),
                       lambda r: r["runs"][3]["raw"][1].update(samples_ts=[35, 35]),
                       lambda r: r["runs"][1]["raw"][0].update(backends="Vulkan")):
            report = fixture()
            change(report)
            with self.assertRaises(ValueError):
                audit.audit(report, *IDENTITY)

    def test_post_download_checks_cannot_substitute_for_a_cool_start(self):
        report = fixture()
        fetch = [s for s in report["conditions"] if s["phase"] == "fetch-llama.tar.gz"]
        for sample, temp in zip(fetch, (81, 80, 74, 70)):
            sample["cpu_max_c"] = temp
        with self.assertRaisesRegex(ValueError, "No valid start"):
            audit.audit(report, *IDENTITY)
