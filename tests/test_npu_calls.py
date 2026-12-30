"""Synthetic request-path controls. No accelerator is required."""
from types import SimpleNamespace
import unittest

from benchmarks import npu_calls as calls

try:
    import numpy as np
except ImportError:
    np = None


class Controls(unittest.TestCase):
    def test_accounting_deltas(self):
        def sample(x):
            return SimpleNamespace(ru_utime=0.25*x, ru_stime=0.125*x, ru_nvcsw=3*x,
                                   ru_nivcsw=x, ru_minflt=5*x, ru_majflt=x)
        self.assertEqual(calls.usage(sample(3), sample(4)),
                         dict(user_cpu_us=250000, system_cpu_us=125000, voluntary_switches=3,
                              involuntary_switches=1, minor_faults=5, major_faults=1))

    def test_balanced_positions_and_paired_ratios(self):
        blocks = []
        for pos in range(4):
            self.assertEqual({order[pos] for order in calls.ORDERS}, set(range(4)))
        for i in range(calls.ROUNDS):
            for k in calls.ORDERS[i % 4]:
                blocks.append(dict(round=i, mode=calls.MODES[k],
                                   request_ns=[(k+1)*(i+1)] * calls.CALLS))
        summary = calls.summarize(blocks)
        self.assertEqual(summary["shared_output"]["paired_mapping_over_mode"], [0.5]*8)
        for bad in (blocks[:-1], blocks[::-1], blocks[:1] + blocks[2:]):
            with self.assertRaises(ValueError):
                calls.summarize(bad)
        blocks[-1]["request_ns"][0] = 0
        with self.assertRaises(ValueError):
            calls.summarize(blocks)


@unittest.skipIf(np is None, "NumPy needed for offline controls")
class RequestPaths(unittest.TestCase):
    def fake(self, reported, corrupt=None):
        counts = dict(created=0, waited=0, shared=0, compiled=0)

        class Request:
            def __init__(self, weights):
                counts["created"] += 1
                self.weights = weights.astype(np.float32)
                self.input = np.zeros((1, len(weights)), dtype=np.float16)
                self.output = np.empty_like(self.input)
                self.pending = False

            def get_input_tensor(self, index):
                return SimpleNamespace(data=self.input)

            def get_output_tensor(self, index):
                if self.pending:
                    raise AssertionError("Read before wait")
                if corrupt == "broadcast":
                    return SimpleNamespace(data=self.output[0])
                return SimpleNamespace(data=self.output)

            def infer(self, args=None, share_outputs=False):
                counts["shared"] += int(share_outputs)
                if args is not None:
                    self.input[:] = args[0]
                self.output[:] = self.input.astype(np.float32) @ self.weights
                if corrupt == "mapping" and args is not None:
                    self.output[:] = np.nan

            def start_async(self):
                self.pending = True

            def wait(self):
                counts["waited"] += 1
                self.pending = False
                if corrupt != "stale":
                    self.infer()

        def compile_model(weights, device, config):
            self.assertEqual(device, "NPU")
            self.assertEqual(config, {"PERFORMANCE_HINT": "LATENCY"})
            counts["compiled"] += 1
            return SimpleNamespace(get_property=lambda key: reported,
                                   create_infer_request=lambda: Request(weights))

        ops = SimpleNamespace(parameter=lambda *a, **kw: None, constant=lambda v: v,
                              matmul=lambda param, weights, *a: weights)
        return SimpleNamespace(compile_model=compile_model), SimpleNamespace(
            Model=lambda results, inputs: results[0], opset13=ops), counts

    def test_reuse_validate_and_wait(self):
        core, ov, counts = self.fake(["NPU.0"])
        result = calls.experiment(core, ov, np, "NPU", 16)
        self.assertEqual(len(result["blocks"]), 32)
        self.assertEqual(len(result["summary"]), 4)
        self.assertEqual(counts, dict(created=1, compiled=1, waited=132, shared=264))
        for block in result["blocks"]:
            self.assertEqual(len(block["request_ns"]), calls.CALLS)
            self.assertGreaterEqual(block["block_wall_ns"], sum(block["request_ns"]))

    def test_mixed_backend_never_executed(self):
        core, ov, counts = self.fake(["NPU.0", "CPU"])
        with self.assertRaisesRegex(ValueError, "execution devices"):
            calls.experiment(core, ov, np, "NPU", 16)
        self.assertEqual(counts["created"], 0)

    def test_stale_and_invalid_results_fail(self):
        for corrupt in ("stale", "mapping"):
            core, ov, _ = self.fake(["NPU.0"], corrupt)
            with self.assertRaisesRegex(ValueError, "numerical"):
                calls.experiment(core, ov, np, "NPU", 16)

    def test_reject_implicitly_broadcast_output(self):
        core, ov, _ = self.fake("NPU.0", "broadcast")
        with self.assertRaisesRegex(ValueError, "shape or dtype"):
            calls.experiment(core, ov, np, "NPU", 16)
