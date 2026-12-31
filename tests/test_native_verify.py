"""Stream-level differential test with a seeded hybrid GGUF and PLE shard."""
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest


def text(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path, meta, tensors):
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta)) + b"".join(meta)
    payload = bytearray()
    for name, dims, kind, data in tensors:
        header += text(name) + struct.pack("<I" + "Q"*len(dims) + "IQ",
                                           len(dims), *dims, kind, len(payload))
        payload += data
        payload += bytes(-len(payload) % 32)
    path.write_bytes(header + bytes(-len(header) % 32) + payload)


def checkpoint(core, table):
    rng = random.Random(231)
    meta = [text("general.architecture") + struct.pack("<I", 8) + text("qwen4exp")]
    for key, value in {
        "block_count": 3, "nextn_predict_layers": 1, "context_length": 256,
        "embedding_length": 128, "attention.head_count": 2, "attention.head_count_kv": 1,
        "attention.key_length": 64, "attention.value_length": 64, "rope.dimension_count": 64,
        "hyper_connection.count": 2, "hyper_connection.low_rank": 16,
        "expert_count": 3, "expert_used_count": 2, "expert_feed_forward_length": 32,
        "expert_shared_feed_forward_length": 32, "attention.indexer.head_count": 2,
        "attention.indexer.key_length": 32, "attention.indexer.top_k": 128,
        "ssm.conv_kernel": 3, "ssm.state_size": 8, "ssm.group_count": 2,
        "ssm.time_step_rank": 4, "ssm.inner_size": 32, "embedding_length_per_layer_input": 64,
        "ple.ngram_size": 3, "ple.heads_per_ngram": 1, "ple.conv_kernel": 3, "ple.eos_token_id": 7,
    }.items():
        meta.append(text("qwen4exp." + key) + struct.pack("<II", 4, value))
    for k, v in [("attention.layer_norm_rms_epsilon", 1e-6), ("rope.freq_base", 1e7)]:
        meta.append(text("qwen4exp." + k) + struct.pack("<If", 6, v))
    for key, kind, fmt, vals in (
        ("attention.recurrent_layers", 7, "B", [1, 0, 0]),
        ("attention.compress_ratios", 5, "i", [0, 4, 4]),
        ("rope.dimension_sections", 5, "i", [11, 11, 10, 0]),
        ("ple.layers", 5, "i", [0]), ("ple.layer_multipliers", 10, "Q", [17, 13, 7]),
        ("ple.head_offsets", 10, "Q", [0, 9]), ("ple.head_vocab_sizes", 10, "Q", [9, 8]),
    ):
        meta.append(text("qwen4exp." + key) + struct.pack("<IIQ", 9, kind, len(vals)) +
                    struct.pack("<" + fmt*len(vals), *vals))

    def packed(rows, size):
        return b"".join(struct.pack("<e", 1/32) + rng.randbytes(size-2) for _ in range(rows))

    tensors = [("token_embd.weight", [128, 8], 66, packed(8, 80)),
               ("output_hi.weight", [128, 3], 68, packed(3, 108)),
               ("output_lo.weight", [128, 5], 66, packed(5, 80)),
               ("output_inv_perm", [8], 26, struct.pack("<8i", 3, 1, 2, 0, 4, 6, 5, 7))]

    def matrix(name, *shape, value=None):
        n = math.prod(shape)
        values = [value]*n if value is not None else [rng.uniform(-0.12, 0.12) for _ in range(n)]
        tensors.append((name, shape, 0, struct.pack(f"<{n}f", *values)))

    def mixer(prefix, head=False):
        matrix(prefix+"norm.weight", 256, value=1.)
        matrix(prefix+("down.weight" if head else "down_inject.weight"), 256, 16 if head else 18)
        matrix(prefix+"up.weight", 16, 256)

    mixer("output_hc_", True)
    for i in range(2):
        prefix = f"blk.{i}."
        mixer(prefix+"hc_attn_")
        mixer(prefix+"hc_ffn_")
        matrix(prefix+"ffn_gate_inp.weight", 128, 3)
        matrix(prefix+"ffn_gate_inp_shexp.weight", 128)
        for part, shape in (("gate", (128, 32)), ("up", (128, 32)), ("down", (32, 128))):
            matrix(prefix+"ffn_"+part+"_exps.weight", *shape, 3)
            matrix(prefix+"ffn_"+part+"_shexp.weight", *shape)
    matrix("blk.0.ple_key.weight", 128, 256)
    matrix("blk.0.ple_value.weight", 128, 128)
    for part in ("conv", "key", "query"):
        matrix("blk.0.ple_norm_"+part+".weight", 256, value=1.)
    matrix("blk.0.ple_conv1d.weight", 3, 1, 256)
    matrix("blk.0.attn_qkv_gate.weight", 128, 96)
    matrix("blk.0.ssm_beta_alpha.weight", 128, 8)
    matrix("blk.0.ssm_dt.bias", 4)
    matrix("blk.0.ssm_a", 4, value=-0.5)
    matrix("blk.0.ssm_norm.weight", 8, value=1.)
    matrix("blk.0.ssm_conv1d.weight", 3, 64)
    matrix("blk.0.ssm_out.weight", 32, 128)
    for part, width in (("q", 256), ("k", 64), ("v", 64), ("output", 128)):
        matrix("blk.1.attn_"+part+".weight", 128, width)
    for part in ("q", "k"):
        matrix("blk.1.attn_"+part+"_norm.weight", 64, value=1.)
    write_gguf(core, meta, tensors)
    split = [text("split.no")+struct.pack("<IH", 2, 1), text("split.count")+struct.pack("<IH", 2, 2)]
    write_gguf(table, split, [("per_layer_token_embd.weight", [64, 17], 8, packed(34, 34))])


def check_stream(case, exe, folder):
    core, table = folder/"core.gguf", folder/"table.gguf"
    checkpoint(core, table)
    frame = 4 + 256*4
    tokens = [7, 1, 4, 6, 2, 3, 0, 5, 2, 1, 6, 4]
    single = [struct.pack("<I", t) for t in tokens]
    missing = 2**32 - 1

    def invoke(mode, data):
        run = subprocess.run([exe, core, table, mode], input=b"".join(data), capture_output=True, timeout=30)
        if run.returncode == 77:
            case.skipTest("The native verifier requires AVX2, FMA and F16C")
        case.assertEqual(run.returncode, 0, run.stderr)
        case.assertEqual(len(run.stdout) % frame, 0)
        return [run.stdout[i:i+frame] for i in range(0, len(run.stdout), frame)], json.loads(run.stderr)

    serial, profile = invoke("serial", single)
    case.assertEqual(len(serial), len(tokens))
    case.assertEqual(profile["positions"], len(tokens)-1)
    # Feed non-greedy committed tokens too. Compare the complete residual bytes,
    # especially the response immediately after an incorrect proposal.
    for accept in (True, False):
        expected = [single[0]]
        requests = [single[0]+struct.pack("<I", missing)]
        for i in range(1, len(tokens)):
            expected.append(single[i])
            prefix, _ = invoke("serial", expected)
            prediction, = struct.unpack_from("<I", prefix[-1])
            proposal = prediction if (i % 2 == 1) == accept else (prediction+1) % 8
            requests.append(single[i]+struct.pack("<I", proposal))
            if proposal == prediction:
                expected.append(struct.pack("<I", proposal))
        truth, _ = invoke("serial", expected)
        actual, stats = invoke("pair", requests)
        case.assertEqual(actual, truth)
        case.assertEqual(stats["positions"], 2*(len(tokens)-1))
        case.assertEqual(stats["pairs"], len(tokens)-1)
        case.assertEqual(stats["matrices"]["68"]["pairs"], len(tokens)-1)
    for data in (single[0], single[0]+single[1], requests[0]+single[1]+struct.pack("<I", 8)):
        result = subprocess.run([exe, core, table, "pair"], input=data, capture_output=True, timeout=10)
        case.assertNotEqual(result.returncode, 0)


class VerifyTests(unittest.TestCase):
    def test_native_pair_sequence(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            exe = folder/"decoder-fixture"
            root = Path(__file__).resolve().parents[1]
            subprocess.run(["make", "-C", root/"runtime", f"BUILD={folder}", exe], check=True, timeout=120)
            check_stream(self, exe, folder)
