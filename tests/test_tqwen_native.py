"""Offline controls for the native CPU/Vulkan comparison."""
import unittest
from benchmarks.tqwen.native_summary import validate


def rows(mode):
    gpu = mode == "vulkan"
    return [dict(n_threads=6, n_gpu_layers=99 if gpu else 0,
                 devices="Vulkan0" if gpu else "none", load_mode="mmap",
                 backends="Vulkan" if gpu else "CPU", gpu_info="Intel Arc" if gpu else "",
                 n_prompt=p, n_gen=g, n_depth=0, samples_ns=[1_000_000_000] * 3)
            for p, g in ((64, 0), (512, 0), (0, 64))]


class NativeTests(unittest.TestCase):
    def test_valid_cpu_and_gpu(self):
        self.assertEqual(validate(rows("cpu"), "cpu", "")["tg64"]["median_tokens_s"], 64)
        self.assertEqual(validate(rows("vulkan"), "vulkan", "offloaded 41/41 layers to GPU")
                         ["pp512"]["median_tokens_s"], 512)

    def test_reject_mismatched_threads(self):
        data = rows("cpu")
        data[0]["n_threads"] = 1
        with self.assertRaises(ValueError):
            validate(data, "cpu", "")

    def test_reject_gpu_fallback(self):
        for log in ("", "offloaded 0/41 layers to GPU", "offloaded 40/41 layers to GPU"):
            with self.subTest(log=log), self.assertRaises(ValueError):
                validate(rows("vulkan"), "vulkan", log)

    def test_reject_bad_samples(self):
        data = rows("cpu")
        data[0]["samples_ns"][1] = 0
        with self.assertRaises(ValueError):
            validate(data, "cpu", "")

    def test_reject_duplicate_workload(self):
        data = rows("cpu")
        data[1] = dict(data[0])
        with self.assertRaises(ValueError):
            validate(data, "cpu", "")
