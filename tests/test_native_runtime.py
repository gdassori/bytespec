"""Compile and test the independent C++20 runtime in the existing offline CI."""
import hashlib
from io import BytesIO
import random
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from speculative.qwen4_gguf_header import TYPES, read_directory
from speculative.qwen4_shared_repack import repack


def text(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def layout_fixture():
    metadata = text("general.architecture") + struct.pack("<I", 8) + text("qwen4exp")
    infos, data = bytearray(), bytearray()
    for kind, (name, block, size) in TYPES.items():
        infos += text("fixture." + name)
        infos += struct.pack("<IQQIQ", 2, block, 2, kind, len(data))
        data += bytes(size*2)
        data += bytes((-len(data)) % 32)
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(TYPES), 1) + metadata + infos
    return header + bytes((-len(header)) % 32) + data


def decode_native(driver, kind, width, packed):
    result = subprocess.run([str(driver), str(kind), str(width), packed.hex()],
                            check=True, capture_output=True, text=True, timeout=10)
    return b"".join(struct.pack("<I", int(line, 16)) for line in result.stdout.splitlines())


def decode_q8(packed):
    out = bytearray()
    for start in range(0, len(packed), 34):
        scale, = struct.unpack_from("<e", packed, start)
        out += struct.pack("<32f", *(x*scale for x in struct.unpack_from("<32b", packed, start+2)))
    return bytes(out)


def check_quant(test, driver):
    # P5_1 independent encoder. Cover all 125 triples and 25 digit pairs.
    raw, expected = bytearray(), bytearray()
    for start in range(0, 128, 16):
        block = bytearray(32)
        codes = [0] * 128
        high = 0
        for lane in range(16):
            a, b, pair = [(start+lane+offset) % radix for offset, radix in
                          ((0, 125), (42, 125), (8, 25))]
            group, j = divmod(lane, 4)
            digits = [a//25, a//5%5, a%5, b//25, b//5%5, b%5, pair//5, pair%5]
            for pos, digit in enumerate(digits):
                codes[32*group+j+4*pos] = (digit-2)*0.125
            field = (pair*32+24)//25
            high |= (field >> 2) << (lane*3)
            for offset, triple in ((0, a), (1, b)):
                block[8*group+j+4*offset] = 2*((triple*128+124)//125)+((field >> offset)&1)
        raw += block + high.to_bytes(6, "little") + struct.pack("<e", 0.125)
        expected += struct.pack("<128f", *codes)
    test.assertEqual(decode_native(driver, 64, 1024, raw), expected)
    for kind, data in ((1, struct.pack("<ee", -1.25, 3.5)), (30, bytes.fromhex("a0bf6040"))):
        test.assertEqual(decode_native(driver, kind, 2, data), struct.pack("<ff", -1.25, 3.5))
    random_source = random.Random(1729)
    for kind, size in ((66, 80), (68, 108)):
        raw = b"".join(struct.pack("<e", scale)+random_source.randbytes(size-2)
                       for scale in (0.25, -0.75, 2**-24, -0.0, 65504.0))
        expected = decode_q8(repack(raw,kind))
        test.assertEqual(decode_native(driver,kind,640,raw),expected)
    raw = b"".join(struct.pack("<e", scale)+random_source.randbytes(32)
                   for scale in (1, -2**-24, -0.0))
    test.assertEqual(decode_native(driver,8,96,raw),decode_q8(raw))
    values = struct.pack("<5f", -0.0, 0.0, 1.75, -0.125, 2**-149)
    test.assertEqual(decode_native(driver,0,5,values),values)

    # Pinned upstream codec nonuniform test vectors; the digest is the exact
    # little-endian decoded FP32 byte sequence, independent of our C++ decoder.
    vectors = {
        63: ("f027e76f8ef1560f028efb72f1002ffe8efb560fbc6691cc3332bc66",
             "83b6c59cd42c41ea3bf5fbe128d97c751fbd9647bf0cdc83491e106f4a430a2c"),
        67: ("9f9f9f9fe76f3092bb3092bb8ef1560f028efb72f1002ffe8efb560fbc6691cc3332bc66022ffb72f1560ffe8efb720f022ffe7c91e83332b3669ae5f1560faa8efb7205562ffed1fb560faa3335b3bb9a9033352ffe7205560ffed1fb720eaa2ffed105cfbb9a911734cfb1",
             "7b70176fca4587bc92a96f7859ba159932d849d1a5b1c20706657c31712d2129"),
        69: ("ef27f027e76f8ef1560f028efb72f1002ffe8efb560fbc6691cc3332bc66",
             "760e79cae07ceb03034a342c5f9a5d61de1c689d7b4bfcb4d406e68740c9abf2"),
    }
    for kind, (raw, digest) in vectors.items():
        got = decode_native(driver,kind,TYPES[kind][1],bytes.fromhex(raw))
        test.assertEqual(hashlib.sha256(got).hexdigest(),digest)
    # Exercise every T3_2 grid scale, using uniform trit -1.
    raw = b"".join(bytes(range(i,i+4))+bytes(104) for i in range(0,256,4))
    weights = b"".join(struct.pack("<128f", *((-0.0 if i==0 else -2**((i-328)/32)),)*128)
                       for i in range(256))
    test.assertEqual(decode_native(driver,67,32768,raw),weights)


class NativeRuntimeTests(unittest.TestCase):
    def test_native_build_and_cross_language_layouts(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            build = workspace / "build"
            subprocess.run(["make", "-C", str(root / "runtime"), "-j2",
                            f"BUILD={build}", "test"],
                           check=True, timeout=120)
            check_quant(self, build / "quant-test")
            executable = build / "bytespec-inspect"
            raw = layout_fixture()
            file = workspace / "model.gguf"
            file.write_bytes(raw)
            reference = read_directory(BytesIO(raw), len(raw))
            result = subprocess.run([str(executable), str(file)], check=True,
                                    capture_output=True, text=True, timeout=10)
            rows = result.stdout.splitlines()
            self.assertEqual(rows[0], "qwen4exp")
            expected = [
                f"{t.name}\t{t.tensor_type.name}\t{t.n_bytes}\t{reference.data_base+t.offset}"
                for t in reference.tensors
            ]
            self.assertEqual(rows[1:], expected)
            file.write_bytes(raw[:-64])
            invalid = subprocess.run([str(executable), str(file)], capture_output=True,
                                     text=True, timeout=10)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertEqual(invalid.stdout, "")


if __name__ == "__main__":
    unittest.main()
