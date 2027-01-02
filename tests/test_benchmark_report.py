import base64
import contextlib
import hashlib
import io
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from report import build, collect

RUN = {"id": 42, "run_attempt": 1, "created_at": "2027-01-01T00:00:00Z"}
REVISION = "a" * 40


def trial(arm, seconds):
    elapsed = int(seconds * 1e9)
    block = {"proposals": [1, 2], "committed": 2, "draft_wall_ns": 10_000_000,
             "prime_wall_ns": 2_000_000, "gather_ns": 1_000_000}
    return {"arm": arm, "tokens": [7] * 64, "elapsed_ns": elapsed, "tok_s": 64e9 / elapsed,
            "blocks": [block, block], "queue_ns": [70_000_000, 72_000_000, 60_000_000],
            "step_ns": [84_000_000, 86_000_000, 61_000_000]}


def session(**changes):
    files = {
        "request.json": {"mode": "intel-decode", "request_id": "GUI-1-test-1"},
        "approved.json": {"source_revision": REVISION},
        "native-decode.json": {"status": "ok", "run_id": "42", "frequency_hz": 1_000_000,
                               "cpu": "private host detail"},
        "mtp4.json": {
            "triple": {"trials": [trial("base", 4), trial("fast", 2), trial("fast", 3), trial("base", 5)]},
            "profiles": {"fast": {"samples": [{"ticks": {"ssm_qkv": 9000}}, {"ticks": {"ssm_qkv": 9200}}]}},
        },
        "oracle4.json": {"trials": [trial("quad", 1)]},
    }
    files.update(changes)
    return files


def log(files, chunk=400):
    archive, entries = io.BytesIO(), []
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as target:
        for key, value in files.items():
            content = json.dumps(value).encode()
            target.writestr(key, content)
            entries.append({"name": key, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()})
    data = archive.getvalue()
    text = base64.b64encode(data).decode()
    parts = [text[i:i + chunk] for i in range(0, len(text), chunk)]
    header = {"format": "zip-base64-v1", "sha256": hashlib.sha256(data).hexdigest(),
              "bytes": len(data), "chunks": len(parts), "files": entries}
    stamp = "2027-01-01T00:00:00.0000000Z "
    return [stamp + "BYTESPEC_EVIDENCE_HEADER " + json.dumps(header),
            *(f"{stamp}BYTESPEC_EVIDENCE_CHUNK {i} {part}" for i, part in enumerate(parts))]


class CollectTest(unittest.TestCase):
    def test_extracts_rates_costs_and_kernels(self):
        record = collect.extract("\n".join(log(session())), RUN)
        fast = record["panels"]["mtp_triple"]["fast"]
        self.assertEqual(fast["tok_s"], [32.0, 21.33333])
        self.assertEqual((fast["blocks"], fast["proposals"], fast["accepted"]), (2, 4, 2))
        self.assertEqual(fast["verify_ms_per_block"], 71)
        self.assertEqual(fast["phases_ms"]["serial"], 61)
        self.assertAlmostEqual(sum(fast["phases_ms"].values()), 2500)
        self.assertEqual(record["kernels_ms"]["fast"]["forward"]["ssm_qkv"], 9.1)

    def test_leaves_out_replays_and_private_fields(self):
        record = collect.extract("\n".join(log(session())), RUN)
        self.assertEqual(list(record["panels"]), ["mtp_triple"])
        self.assertNotIn("private host detail", json.dumps(record))
        self.assertNotIn("tokens", json.dumps(record))

    def test_rejects_damaged_evidence(self):
        lines = log(session())
        changed = lines[1][:-5] + ("A" if lines[1][-5] != "A" else "B") + lines[1][-4:]
        for damaged in (lines[:-1], lines[1:], [lines[0], changed, *lines[2:]], [*lines, lines[1]]):
            with self.subTest(lines=len(damaged)), self.assertRaises(collect.EvidenceError):
                collect.extract("\n".join(damaged), RUN)

    def test_rejects_inconsistent_or_foreign_results(self):
        wrong = trial("base", 4)
        wrong["tok_s"] *= 2
        foreign = {**session()["native-decode.json"], "run_id": "41"}
        unsafe = trial("<script>", 4)
        for files in (session(**{"mtp4.json": {"trials": [wrong]}}),
                      session(**{"native-decode.json": foreign}),
                      session(**{"mtp4.json": {"trials": [unsafe]}})):
            with self.assertRaises(collect.EvidenceError):
                collect.extract("\n".join(log(files)), RUN)

    def test_rejects_mixed_speculation_counts(self):
        other = trial("base", 4)
        other["blocks"] = [{**other["blocks"][0], "committed": 1}, other["blocks"][1]]
        with self.assertRaises(collect.EvidenceError):
            collect.panel([trial("base", 4), other])

    def test_rejects_empty_profiles_clocks_and_durations(self):
        stopped = {**trial("base", 4), "elapsed_ns": 0}
        silent = {**session()["native-decode.json"], "frequency_hz": 0}
        empty = {"profiles": {"fast": {"samples": []}}}
        for files in (session(**{"native-decode.json": silent}), session(**{"mtp4.json": empty}),
                      session(**{"mtp4.json": {"trials": [stopped]}})):
            with self.assertRaises(collect.EvidenceError):
                collect.extract("\n".join(log(files)), RUN)

    def test_extracts_memory_use(self):
        files = session()
        files["native-decode.json"].update(
            mem_available_kib=3000, samples=[{"mem_available_kib": n} for n in (2900, None, 1000, 2000)])
        files["mtp4.json"].update(matrix_bytes=500, weight_bytes=40, signed_bytes=3)
        record = collect.extract("\n".join(log(files)), RUN)
        self.assertEqual(record["memory_bytes"], {"target_weights": 500, "draft_weights": 40,
                                                  "signed_copies": 3, "peak_use": 2000 * 1024})
        self.assertEqual(collect.extract("\n".join(log(session())), RUN)["memory_bytes"], {})

    def test_job_log_accepts_color_codes(self):
        calls = []

        def api(path, *options):
            calls.append((path, options))
            return b'{"jobs": [{"id": 7}]}' if path.endswith("/jobs") else b"\x1b[36mlog\x1b[0m"

        original, collect.api = collect.api, api
        try:
            self.assertEqual(collect.job_log("o/r", RUN), "\x1b[36mlog\x1b[0m")
        finally:
            collect.api = original
        self.assertEqual(calls[-1], ("repos/o/r/actions/jobs/7/logs", ("--allow-escape-sequences",)))

    def test_failed_session_has_no_rates(self):
        report = {**session()["native-decode.json"], "status": "deferred"}
        record = collect.extract("\n".join(log(session(**{"native-decode.json": report}))), RUN)
        self.assertEqual(record["panels"], {})

    def test_one_bad_run_does_not_stop_the_others(self):
        runs = [{**RUN, "id": 41}, RUN]
        logs = {41: "no evidence", 42: "\n".join(log(session()))}
        with (tempfile.TemporaryDirectory() as path, contextlib.redirect_stdout(io.StringIO()) as output,
              mock.patch.object(collect, "runs", return_value=runs),
              mock.patch.object(collect, "job_log", side_effect=lambda _, run: logs[run["id"]]) as fetch):
            self.assertEqual(collect.collect(Path(path)), (1, 1))
            self.assertEqual([p.name for p in Path(path).iterdir()], ["42.json"])
            self.assertEqual(collect.collect(Path(path)), (0, 1))
            self.assertEqual(fetch.call_count, 3)
        self.assertIn("Run 41 was not imported", output.getvalue())


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.record = collect.extract("\n".join(log(session())), RUN)
        self.note = {"pr": 5, "runs": [42], "title": "Title", "note": "Note", "backend": "gpu",
                     "protocol": "B3", "panel": "mtp_triple", "arm": "fast", "control": "base"}

    def test_compares_a_reviewed_run_with_its_control(self):
        entry, = build.assemble({42: self.record}, {"excluded": {}, "versions": [self.note]})
        self.assertTrue(entry["reviewed"])
        self.assertEqual(entry["control"]["wins"], [2, 2])
        self.assertEqual(entry["code"], "https://github.com/gdassori/bytespec/pull/5")

    def test_new_run_appears_without_a_note(self):
        with mock.patch.object(build, "pull_request", return_value=(9, "New kernel")):
            entry, = build.assemble({42: self.record}, {"excluded": {}, "versions": []})
        self.assertFalse(entry["reviewed"])
        self.assertEqual((entry["pr"], entry["title"], entry["arm"]), (9, "New kernel", "fast"))

    def test_excluded_run_stays_out(self):
        self.assertEqual(build.assemble({42: self.record}, {"excluded": {"42": "Repeat"}, "versions": []}), [])

    def test_curated_notes_are_consistent(self):
        curated = json.loads((build.ROOT / "versions.json").read_text(encoding="utf-8"))
        used = [run for note in curated["versions"] for run in note["runs"]]
        self.assertEqual(len(used), len(set(used)))
        self.assertFalse(set(used) & set(map(int, curated["excluded"])))
        for note in curated["versions"]:
            with self.subTest(pr=note["pr"]):
                self.assertLessEqual(set(note), build.FIELDS)
                self.assertIn(note["backend"], ("cpu", "gpu"))
                self.assertTrue("tok_s" in note or {"panel", "arm"} <= set(note))


class LongRunTest(unittest.TestCase):
    def test_long_runs_stay_out_of_the_short_series(self):
        curated = json.loads((build.ROOT / "versions.json").read_text(encoding="utf-8"))
        runs = build.long_runs(curated)
        self.assertEqual(len(runs), len(curated["long_runs"]))
        short = {run for version in curated["versions"] for run in version["runs"]}
        for source, run in zip(curated["long_runs"], runs):
            self.assertIn(str(source["run"]), curated["excluded"])
            self.assertNotIn(source["run"], short)
            self.assertNotIn("run", run)
            self.assertEqual(len(run["decode_tok_s"]), len(run["first_token_s"]))
            self.assertEqual(len(run["decode_tok_s"]), len(run["total_s"]))
            self.assertLessEqual(run["accepted"], run["proposals"])
            for first, rate, total in zip(run["first_token_s"], run["decode_tok_s"], run["total_s"]):
                self.assertAlmostEqual(first + run["decode_tokens"] / rate, total, delta=0.01)
        self.assertEqual(build.long_runs({}), [])

    def test_other_engines_stay_out_of_the_version_series(self):
        curated = json.loads((build.ROOT / "versions.json").read_text(encoding="utf-8"))
        short = {run for version in curated["versions"] for run in version["runs"]}
        for source, engine in zip(curated["other_engines"], build.other_engines(curated)):
            self.assertIn(str(source["run"]), curated["excluded"])
            self.assertNotIn(source["run"], short)
            for key in ("serial_tok_s", "decode_tok_s", "long_decode_tok_s"):
                self.assertGreater(engine[key], 0)
            # The long test has the same size in both programs.
            self.assertEqual([(r["prompt_tokens"], r["decode_tokens"]) for r in curated["long_runs"]],
                             [(engine["prompt_tokens"], engine["decode_tokens"])] * len(curated["long_runs"]))
            self.assertAlmostEqual(engine["prompt_tokens"] / engine["long_prompt_tok_s"], engine["first_token_s"], delta=0.01)
            self.assertIn(str(source["run"]), engine["url"])
        self.assertEqual(build.other_engines({}), [])

    def test_engine_sizes_are_complete(self):
        curated = json.loads((build.ROOT / "versions.json").read_text(encoding="utf-8"))
        sizes = build.engine_sizes(curated)
        self.assertIn(str(curated["engine_sizes"]["run"]), curated["excluded"])
        self.assertIn(str(curated["engine_sizes"]["run"]), sizes["url"])
        self.assertIn(str(curated["engine_sizes"]["bytespec_run"]), sizes["bytespec_url"])
        self.assertEqual(sizes["bytespec_pr"], 247)
        self.assertNotIn("run", sizes)
        for row in sizes["rows"]:
            for side in ("bytespec", "processor", "vulkan"):
                self.assertTrue(row.get(side) is None or len(row[side]) == 3)
        for answer in sizes["agreement"]:
            self.assertLessEqual(answer["same"], answer["of"])
        self.assertIsNone(build.engine_sizes({}))

    def test_page_ids_are_unique_and_links_resolve(self):
        page = (build.ROOT / "web" / "index.html").read_text(encoding="utf-8")
        ids = re.findall(r' id="([^"]+)"', page)
        self.assertEqual(len(ids), len(set(ids)))
        for link in re.findall(r'href="#([^"]*)"', page):
            self.assertIn(link, ids)


if __name__ == "__main__":
    unittest.main()
