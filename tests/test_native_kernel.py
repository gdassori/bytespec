from pathlib import Path
import json
import random
import struct
import subprocess
import tempfile
import unittest

from benchmarks.native_runtime.kernel_summary import compare_outputs, validate_sample


def text(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def fixture():
    rng = random.Random(42)
    metadata = text("general.architecture") + struct.pack("<I", 8) + text("qwen4exp")
    infos, data = bytearray(), bytearray()
    for kind, size, width in ((63, 28, 128), (67, 108, 512), (69, 30, 128)):
        infos += text(f"fixture.{kind}") + struct.pack("<IQQIQ", 2, width, 19, kind, len(data))
        for _ in range(19):
            if kind == 67:
                data += rng.randbytes(size)
            else:
                scales = struct.pack("<e", 0.25) * (1 if kind == 63 else 2)
                data += scales + rng.randbytes(size - len(scales))
        data += bytes((-len(data)) % 32)
    header = struct.pack("<4sIQQ", b"GGUF", 3, 3, 1) + metadata + infos
    return header + bytes((-len(header)) % 32) + data


class KernelTests(unittest.TestCase):
    def test_validation(self):
        sample = dict(type=63, mode="scalar", tensor="fixture", width=128, rows=19,
                      packed_bytes=19*28, threads=6, avx2_available=True, seconds=[0.1]*5)
        self.assertEqual(validate_sample(sample,63,"scalar")["rows"], 19)
        for key, value in (("seconds", [float("nan")]*5), ("rows", True),
                           ("avx2_available", False), ("packed_bytes", 1)):
            with self.assertRaises(ValueError):
                validate_sample(dict(sample, **{key:value}),63,"scalar")
        self.assertEqual(compare_outputs(struct.pack("<f",1),struct.pack("<f",1),1),0)
        for bad in (b"",struct.pack("<f",float("nan")),struct.pack("<f",2)):
            with self.assertRaises(ValueError):
                compare_outputs(struct.pack("<f",1),bad,1)

    def test_benchmark_fixture(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            build = folder / "build"
            exe = build / "bytespec-kernel-bench"
            subprocess.run(["make","-C",str(root/"runtime"),"-j2",f"BUILD={build}",str(exe)],
                           check=True,timeout=120)
            model = folder / "model.gguf"
            model.write_bytes(fixture())
            # A valid architecture-free PLE shard reaches the (deliberately
            # incomplete) primary fixture. A wrong shard must fail earlier.
            table = folder / "table.gguf"
            for shard, message in ((0, b"split identity"), (1, b"qwen4exp.block_count")):
                h = (struct.pack("<4sIQQ", b"GGUF", 3, 1, 2) +
                     text("split.no") + struct.pack("<IH", 2, shard) +
                     text("split.count") + struct.pack("<IH", 2, 2) +
                     text("per_layer_token_embd.weight") + struct.pack("<IQQIQ", 2, 128, 1, 8, 0))
                table.write_bytes(h + bytes((-len(h)) % 32) + bytes(136))
                reply = subprocess.run([exe, model, "--decode", table], input=bytes(4),
                                       capture_output=True, timeout=10)
                self.assertEqual(reply.returncode, 1)
                self.assertIn(message, reply.stderr)
                self.assertFalse(reply.stdout)
            kinds = json.loads(subprocess.check_output([str(exe),str(model),"--list"]))
            self.assertEqual(kinds,[63,67,69])
            for kind in kinds:
                scalar = folder / f"{kind}.scalar.bin"
                avx2 = folder / f"{kind}.avx2.bin"
                cmd = [str(exe),str(model),str(kind)]
                a = json.loads(subprocess.check_output(cmd+["scalar",str(scalar)]))
                self.assertEqual(a["rows"],19)
                self.assertEqual(a["threads"],6)
                if a["avx2_available"]:
                    b = json.loads(subprocess.check_output(cmd+["avx2",str(avx2)]))
                    self.assertEqual(validate_sample(a,kind,"scalar"),validate_sample(b,kind,"avx2"))
                    compare_outputs(scalar.read_bytes(),avx2.read_bytes(),19)
                else:
                    # Non-AVX2 hosts must refuse the advertised optimized mode.
                    self.assertNotEqual(subprocess.run(cmd+["avx2",str(avx2)],capture_output=True).returncode,0)
                self.assertNotEqual(subprocess.run(cmd+["scalar",str(scalar)],capture_output=True).returncode,0)


if __name__ == "__main__":
    unittest.main()
