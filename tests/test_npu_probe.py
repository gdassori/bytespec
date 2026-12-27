"""Control-flow tests with an explicitly fake OpenVINO runtime.

These do not verify operation support or performance on an Intel NPU.
"""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "npu_probe.py"
SPEC = importlib.util.spec_from_file_location("npu_probe", SCRIPT)
probe_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe_module)

try:
    import numpy as np
except ImportError:
    np = None


class DeviceVerificationTest(unittest.TestCase):
    def test_strict_execution_device(self):
        verify = probe_module.verified_execution
        self.assertTrue(verify("NPU", ["NPU.0"]))
        self.assertTrue(verify("NPU.0", ["NPU.0"]))
        self.assertFalse(verify("NPU.0", ["NPU.1"]))
        self.assertFalse(verify("NPU", ["NPU", "CPU"]))
        self.assertFalse(verify("NPU", []))
        self.assertFalse(verify("NPU", None))
        self.assertFalse(verify("NPU", ["AUTO:NPU"]))
        with self.assertRaises(ValueError):
            probe_module.probe("AUTO", 256, 1, 1)

    def test_dependency_absence(self):
        with patch.object(probe_module.importlib, "import_module", side_effect=ImportError("absent")):
            result = probe_module.probe("NPU", 256, 0, 1)
        self.assertEqual(result["status"], "dependency_missing")
        self.assertFalse(result["execution_verified"])


@unittest.skipIf(np is None, "NumPy required for synthetic numeric tests")
class FakeRuntimeTest(unittest.TestCase):
    def fake_openvino(self, devices, reported, corrupt=False, compile_error=False):
        calls = SimpleNamespace(compile_devices=[], infer_count=0)

        class Request:
            def __init__(self, weights):
                self.weights = weights

            def infer(self, args):
                calls.infer_count += 1
                self.output = args[0].astype(np.float32) @ self.weights.astype(np.float32)
                if corrupt:
                    self.output += 100

            def get_output_tensor(self, index):
                return SimpleNamespace(data=self.output.astype(np.float16))

        class Compiled:
            def __init__(self, weights):
                self.weights = weights

            def get_property(self, key):
                return reported

            def create_infer_request(self):
                return Request(self.weights)

        class Core:
            available_devices = devices

            def get_property(self, device, key):
                return "fake"

            def compile_model(self, model, device):
                calls.compile_devices.append(device)
                if compile_error:
                    raise RuntimeError("fake compile failure")
                return Compiled(model)

        ops = SimpleNamespace(parameter=lambda *args, **kwargs: None,
                              constant=lambda weights: weights,
                              matmul=lambda parameter, weights, *args: weights)
        ov = SimpleNamespace(Core=Core, Model=lambda outputs, *args: outputs[0],
                             opset13=ops, __version__="FAKE")
        return ov, calls

    def test_unavailable_never_compiles(self):
        ov, calls = self.fake_openvino(["CPU"], ["CPU"])
        result = probe_module.probe("NPU", 16, 1, 2, ov=ov, np=np)
        self.assertEqual(result["status"], "device_unavailable")
        self.assertEqual(calls.compile_devices, [])

    def test_rejects_cpu_fallback(self):
        ov, calls = self.fake_openvino(["NPU.0", "CPU"], ["CPU"])
        result = probe_module.probe("NPU", 16, 1, 2, ov=ov, np=np)
        self.assertEqual(result["status"], "execution_device_unverified")
        self.assertEqual(calls.compile_devices, ["NPU"])
        self.assertEqual(calls.infer_count, 0)

    def test_validated_samples(self):
        ov, calls = self.fake_openvino(["NPU"], ["NPU"])
        result = probe_module.probe("NPU", 16, 1, 2, ov=ov, np=np)
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["execution_verified"])
        self.assertTrue(result["validation_passed"])
        self.assertEqual(len(result["sample_seconds"]), 2)
        self.assertEqual(calls.infer_count, 3)

    def test_bad_output(self):
        ov, _ = self.fake_openvino(["NPU"], ["NPU"], corrupt=True)
        result = probe_module.probe("NPU", 16, 0, 1, ov=ov, np=np)
        self.assertEqual(result["status"], "validation_failed")
        self.assertFalse(result["validation_passed"])

    def test_compile_error(self):
        ov, _ = self.fake_openvino(["NPU"], ["NPU"], compile_error=True)
        result = probe_module.probe("NPU", 16, 0, 1, ov=ov, np=np)
        self.assertEqual(result["status"], "runtime_error")
        self.assertEqual(result["phase"], "compile")
        self.assertFalse(result["execution_verified"])


if __name__ == "__main__":
    unittest.main()
