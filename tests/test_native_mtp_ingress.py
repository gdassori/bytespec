"""Native checkpoint ingress controls. Small seeded GGUF fixture, not throughput evidence."""
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest

from speculative.qwen4_shared_repack import repack

D, HC, VOCAB = 128, 2, 6


def text(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def q8_decode(raw):
    out = []
    for i in range(0, len(raw), 34):
        scale, = struct.unpack_from("<e", raw, i)
        out.extend(scale * v for v in struct.unpack_from("<32b", raw, i + 2))
    return out


def fixture(rotated=False):
    rng = random.Random(191)
    meta = [text("general.architecture") + struct.pack("<I", 8) + text("qwen4exp")]
    fields = dict(block_count=2, nextn_predict_layers=1, context_length=4096,
                  embedding_length=D, **{
                      "attention.head_count": 2, "attention.head_count_kv": 1,
                      "attention.key_length": 64, "attention.value_length": 64,
                      "rope.dimension_count": 64, "hyper_connection.count": HC,
                      "hyper_connection.low_rank": 16, "expert_count": 4,
                      "expert_used_count": 2, "expert_feed_forward_length": 64,
                      "expert_shared_feed_forward_length": 64,
                      "attention.indexer.head_count": 2, "attention.indexer.key_length": 32,
                      "attention.indexer.top_k": 128, "ssm.conv_kernel": 4,
                      "ssm.state_size": 8, "ssm.group_count": 2,
                      "ssm.time_step_rank": 4, "ssm.inner_size": 128})
    for key, value in fields.items():
        meta.append(text("qwen4exp." + key) + struct.pack("<II", 4, value))
    for key, value in (("attention.layer_norm_rms_epsilon", 1e-6), ("rope.freq_base", 10000.0)):
        meta.append(text("qwen4exp." + key) + struct.pack("<If", 6, value))
    for key, kind, fmt, values in (
        ("attention.recurrent_layers", 7, "B", [1, 0]),
        ("attention.compress_ratios", 5, "i", [0, 4]),
        ("rope.dimension_sections", 5, "i", [11, 11, 10, 0]),
    ):
        meta.append(text("qwen4exp." + key) + struct.pack("<IIQ", 9, kind, len(values)) +
                    struct.pack("<" + fmt * len(values), *values))
    if rotated:
        meta.append(text("prism.hadamard.weight_names") + struct.pack("<IIQ", 9, 8, 1) +
                    text("blk.1.nextn.eh_proj.weight"))
    embedding = [struct.pack("<e", 0.25) + rng.randbytes(78) for _ in range(VOCAB)]
    enorm = [f32(0.7 + rng.random()) for _ in range(D)]
    hnorm = [f32(0.5 + rng.random()) for _ in range(D * HC)]
    projection = [b"".join(struct.pack("<e", 0.03125) + rng.randbytes(32)
                           for _ in range(D * 2 // 32)) for _ in range(D)]
    tensors = [
        ("token_embd.weight", [D, VOCAB], 66, b"".join(embedding)),
        ("blk.1.nextn.enorm.weight", [D], 0, struct.pack(f"<{D}f", *enorm)),
        ("blk.1.nextn.hnorm.weight", [D * HC], 0, struct.pack(f"<{D * HC}f", *hnorm)),
        ("blk.1.nextn.eh_proj.weight", [2 * D, D], 8, b"".join(projection)),
    ]
    infos, data = bytearray(), bytearray()
    for name, dims, kind, raw in tensors:
        infos += text(name) + struct.pack("<I" + "Q" * len(dims) + "IQ",
                                         len(dims), *dims, kind, len(data))
        data += raw
        data += bytes((-len(data)) % 32)
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta)) + b"".join(meta) + infos
    raw = header + bytes((-len(header)) % 32) + data
    decoded = [q8_decode(repack(row, 66)) for row in embedding]

    def rms(row, w):
        scale = 1 / math.sqrt(math.fsum(x * x for x in row) / D + f32(1e-6))
        return [f32(x * scale * v) for x, v in zip(row, w)]

    expected = []
    for lane in range(HC):
        joined = rms(decoded[1], enorm) + rms(decoded[2 + lane], hnorm[lane * D:(lane + 1) * D])
        expected.extend(f32(math.fsum(x * y for x, y in zip(q8_decode(row), joined)))
                        for row in projection)
    return raw, expected


class NativeIngressTests(unittest.TestCase):
    def test_packed_and_dense_against_python(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            binary = folder / "build" / "bytespec-kernel-bench"
            subprocess.run(["make", "-C", str(root / "runtime"), "-j2",
                            f"BUILD={binary.parent}", str(binary)], check=True, timeout=120)
            model = folder / "fixture.gguf"
            raw, expected = fixture()
            model.write_bytes(raw)
            for mode in ("packed", "dense"):
                output = folder / (mode + ".bin")
                report = json.loads(subprocess.check_output([
                    str(binary), str(model), "--mtp-ingress", "1", mode, str(output)]))
                self.assertEqual(report["rows"], HC * D)
                self.assertEqual(report["hidden_source"], "adjacent_checkpoint_embeddings_not_target_state")
                result = struct.unpack(f"<{HC * D}f", output.read_bytes())
                for a, b in zip(result, expected):
                    self.assertLessEqual(abs(a-b), 1e-6 * (1+abs(b)))
            model.write_bytes(fixture(rotated=True)[0])
            denied = subprocess.run([str(binary), str(model), "--mtp-ingress", "1", "packed",
                                     str(folder / "denied.bin")], capture_output=True)
            self.assertNotEqual(denied.returncode, 0)
            self.assertFalse((folder / "denied.bin").exists())


if __name__ == "__main__":
    unittest.main()
