"""Offline audit controls; all inputs are synthetic, not device evidence."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest

from benchmarks import audit_npu_calls as audit
from benchmarks import npu_calls as calls

SHA = "a" * 40


def fixture():
    reports = {}
    session = dict(schema_version=1, type="thinkpad_session", status="ok", phase="complete",
                   git_revision=SHA, run_id="23", attempt="1", event="push", kernel="test",
                   start_below_c=80, stop_at_c=95, conditions=[],
                   probes={"CPU": ["CPU"], "GPU": ["GPU.0"], "NPU": ["NPU.0"]},
                   request_paths={})
    for phase in audit.PHASES:
        values = [81, 75, 82, 90] if phase.startswith("request-paths-") else [75, 76]
        session["conditions"].extend(dict(phase=phase, ac_online=True, cpu_max_c=t)
                                     for t in values)
    for device in audit.DEVICES:
        report = dict(schema_version=1, type="openvino_request_paths", status="ok",
                      git_revision=SHA, requested_device=device, kernel="test",
                      device_name=device, openvino_version="test", numpy_version="test",
                      warmup_per_mode=4, calls_per_block=16, rounds=8, results=[])
        session["request_paths"][device] = {}
        for width in calls.WIDTHS:
            blocks = []
            for i in range(calls.ROUNDS):
                for k in calls.ORDERS[i % 4]:
                    samples = [200 * (i + 1) * (k + 1)] * calls.CALLS
                    blocks.append(dict(round=i, mode=calls.MODES[k], request_ns=samples,
                                       block_wall_ns=sum(samples)+100, max_abs_error=0.01,
                                       **dict.fromkeys(audit.COUNTERS, 32)))
            summaries = {mode: dict(median_request_ns=900 * (k+1), median_ratio=1/(k+1),
                                    paired_mapping_over_mode=[1/(k+1)]*8)
                         for k, mode in enumerate(calls.MODES)}
            report["results"].append(dict(width=width, execution_devices=[device],
                                          blocks=blocks, summary=summaries))
            session["request_paths"][device][str(width)] = {
                name: m["median_ratio"] for name, m in summaries.items()}
        reports[device] = report
    return session, reports["CPU"], reports["NPU"]


def run(items):
    return audit.audit(*(json.dumps(x).encode() for x in items),
                       revision=SHA, run_id=23, attempt=1)


class RequestAudit(unittest.TestCase):
    def test_paired_ratios_and_usage(self):
        items = fixture()
        result = run(items)
        metrics = result["results"]["NPU"]["2048"]["shared_output"]
        self.assertEqual(metrics["median_ratio"], 0.5)
        self.assertEqual(metrics["per_request_usage"]["system_cpu_us"], 2)
        self.assertEqual(result["max_sampled_cpu_c"], 90)
        self.assertEqual(result["source_sha256"]["CPU"],
                         sha256(json.dumps(items[1]).encode()).hexdigest())
        self.assertFalse(result["mitigation_cost_measured"])
        self.assertFalse(result["numerics_independently_recomputed"])

    def test_reject_inconsistent_reports(self):
        changes = (
            lambda s, r: s.update(status="deferred"),
            lambda s, r: s.update(attempt="2"),
            lambda s, r: s["conditions"][0].update(ac_online=False),
            lambda s, r: s["conditions"][-1].update(cpu_max_c=95),
            lambda s, r: s["conditions"].pop(-1),
            lambda s, r: s["request_paths"]["NPU"]["256"].update(mapping=2),
            lambda s, r: r.update(git_revision="b"*40),
            lambda s, r: r.update(openvino_version="different"),
            lambda s, r: r["results"][0].update(execution_devices=["CPU"]),
            lambda s, r: r["results"][0]["blocks"][0].update(round=False),
            lambda s, r: r["results"][0]["blocks"][0].update(block_wall_ns=1),
            lambda s, r: r["results"][0]["blocks"][0].update(system_cpu_us=-1),
            lambda s, r: r["results"][0]["blocks"][0].update(max_abs_error=-1),
            lambda s, r: r["results"][0]["blocks"].pop(),
            lambda s, r: r["results"][0]["summary"]["mapping"].update(median_ratio=2),
            lambda s, r: r["results"][0]["summary"]["mapping"].update(
                paired_mapping_over_mode=[1]*7),
        )
        for change in changes:
            with self.subTest(change=change):
                items = fixture()
                change(items[0], items[2])
                with self.assertRaises(ValueError):
                    run(items)

    def test_reject_duplicate_keys_and_invalid_json(self):
        items = fixture()
        raw = [json.dumps(x).encode() for x in items]
        for bad in (b'{"status":"ok","status":"failed"}', b'{"value":NaN}',
                    b'{"value":1e999}'):
            with self.assertRaises(ValueError):
                audit.audit(raw[0], raw[1], bad, revision=SHA, run_id=23, attempt=1)

    def test_no_cool_admission(self):
        items = fixture()
        for row in items[0]["conditions"]:
            if row["phase"] == "request-paths-NPU":
                row["cpu_max_c"] = 81
        with self.assertRaisesRegex(ValueError, "admission"):
            run(items)


if __name__ == "__main__":
    unittest.main()
