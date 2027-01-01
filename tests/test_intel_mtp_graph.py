"""Check the next-token graph at full dimensions without loading matrix payloads."""
from array import array
from hashlib import sha256
from io import BytesIO
from math import prod
from types import SimpleNamespace
import unittest

from benchmarks.native_runtime import intel_graph as g, intel_mtp_graph as mtp
from speculative.qwen4_gguf_header import TYPES


def _core():
    meta = {
        "block_count": 41, "nextn_predict_layers": 1, "context_length": 2048,
        "embedding_length": 2048, "hyper_connection.count": 4, "hyper_connection.low_rank": 256,
        "expert_count": 256, "expert_used_count": 8, "expert_feed_forward_length": 512,
        "expert_shared_feed_forward_length": 512, "attention.head_count": 16,
        "attention.head_count_kv": 2, "attention.key_length": 256, "attention.value_length": 256,
        "attention.layer_norm_rms_epsilon": 1e-6, "attention.indexer.top_k": 2048,
        "attention.recurrent_layers": [True, True, True, False]*10 + [False],
        "attention.compress_ratios": [0, 0, 0, 4]*10 + [4], "rope.dimension_count": 64,
        "rope.dimension_sections": [11, 11, 10, 0], "rope.freq_base": 1e7, "ssm.conv_kernel": 4,
        "ssm.state_size": 128, "ssm.group_count": 16, "ssm.time_step_rank": 32,
        "ssm.inner_size": 4096, "ple.ngram_size": 3, "ple.conv_kernel": 4, "ple.layers": [1],
    }
    metadata = {"qwen4exp." + key: value for key, value in meta.items()}
    metadata["general.architecture"] = "qwen4exp"
    tensors = []
    constants = BytesIO()

    def tensor(name, kind, *shape):
        _, count, size = TYPES[kind]
        tensors.append(SimpleNamespace(name=name, shape=shape, kind=kind, offset=constants.tell(),
                                       n_bytes=prod(shape)//count*size))

    # Put a high-tier token at the last logical ID.
    tensor("output_inv_perm", 26, 248320)
    constants.write(array("i", reversed(range(248320))))
    for name, width in (("nextn.enorm", 2048), ("nextn.hnorm", 8192), ("hc_attn_norm", 8192),
                        ("attn_q_norm", 256), ("attn_k_norm", 256), ("hc_ffn_norm", 8192),
                        ("nextn.hc_head_norm", 8192)):
        tensor("blk.40." + name + ".weight", 0, width)
        constants.write(array("f", [1.0]) * width)
    tensor("token_embd.weight", 66, 2048, 248320)
    tensor("output_hi.weight", 68, 2048, 40960)
    tensor("output_lo.weight", 66, 2048, 207360)
    tensor("blk.40.nextn.eh_proj.weight", 8, 4096, 2048)
    for stem, rows in (("hc_attn_", 260), ("hc_ffn_", 260), ("nextn.hc_head_", 256)):
        suffix = "down_inject" if rows == 260 else "down"
        tensor("blk.40." + stem + suffix + ".weight", 8, 8192, rows)
        tensor("blk.40." + stem + "up.weight", 8, 256, 8192)
    for name, width, rows in (("q", 2048, 8192), ("k", 2048, 512), ("v", 2048, 512),
                              ("output", 4096, 2048)):
        tensor("blk.40.attn_" + name + ".weight", 8, width, rows)
    tensor("blk.40.ffn_gate_inp.weight", 0, 2048, 256)
    tensor("blk.40.ffn_gate_inp_shexp.weight", 0, 2048, 1)
    for name, width, rows in (("gate", 2048, 512), ("up", 2048, 512), ("down", 512, 2048)):
        tensor("blk.40.ffn_" + name + "_exps.weight", 8, width, rows, 256)
        tensor("blk.40.ffn_" + name + "_shexp.weight", 8, width, rows)
    return constants, SimpleNamespace(metadata=metadata, tensors=tensors, data_base=0)


def fixture():
    return mtp._Draft(*_core(), lambda: None).build()


class DraftGraphTests(unittest.TestCase):
    def test_draft_gain_digests_match_loaded_vectors(self):
        stream, directory = _core()
        expected = {}
        for i, name in enumerate(("nextn.hnorm", "hc_attn_norm", "hc_ffn_norm"), 1):
            tensor = next(t for t in directory.tensors if t.name == "blk.40." + name + ".weight")
            values = array("f", [float(i)]) * 8192
            stream.seek(tensor.offset)
            stream.write(values)
            expected[name] = sha256(values).hexdigest()
        self.assertEqual(mtp._Draft(stream, directory, lambda: None).build().norm_sha256, expected)

    def test_ingress_lanes_and_prime_cut(self):
        plan = fixture()
        full, prime = plan.programs
        self.assertEqual((len(full), len(prime)), (41, 12))
        self.assertEqual(prime, full[:12])
        self.assertEqual(prime[0][:4], (96, 4, 1, 1))
        hidden, concat, enorm, hnorm, epsilon = prime[0][4]
        self.assertEqual(hidden, plan.hidden)
        self.assertEqual(concat + 4*4096, g.ARENA_FLOATS)
        self.assertEqual(hnorm, enorm + 2048)
        self.assertEqual(epsilon, g._bits(1e-6))
        for index, pair in enumerate(prime[1:3]):
            self.assertEqual(pair[:4], (g.MAT, 2048, 1, 1))
            self.assertEqual(pair[5], "blk.40.nextn.eh_proj.weight")
            self.assertEqual(pair[4], [concat + index*8192, hidden + index*4096,
                                       4096, 2048, 2, 8, 4352, 0, 0, 0, 0])
        self.assertEqual(prime[3][0], g.NORMALIZE)
        self.assertEqual(prime[3][4][0], hidden)
        self.assertEqual(prime[-1][:4], (g.ROTATE, 18, 1, 1))
        self.assertEqual(full[12][:4], (g.ATTENTION, 16, 1, 1))
        keys, values = prime[-1][4][6:8]
        self.assertEqual(full[12][4][2:4], [keys, values])
        self.assertEqual(values, keys + 65*512)
        self.assertEqual(plan.state_spans, ((keys, 65*512), (values, 65*512)))
        self.assertEqual([len(prime[-1][4]), len(full[12][4])], [14, 8])

    def test_routing_and_vocabulary(self):
        plan = fixture()
        full = plan.programs[0]
        names = {name for *_, name in full if name}
        self.assertEqual(len(names), 20)
        self.assertEqual(sum(plan.tensors[name].n_bytes for name in names), 983183360)
        self.assertNotIn("output_lo.weight", names)
        self.assertEqual([op[4][0] for op in full if op[0] == g.SCATTER], [plan.hidden]*2)
        selection = full[21][4][1]
        self.assertEqual(full[21][0], g.ROUTE)
        self.assertEqual(full[21][4][3:5], [256, 8])
        for i in (22, 23, 25):
            _, _, _, slots, params, _ = full[i]
            self.assertEqual(slots, 8)
            self.assertEqual(params[7:9], [8, selection])
            self.assertEqual(params[10], int(i == 25))
            at = params[9]
            self.assertEqual(plan.arena[at:at+256], array("f", range(256)))
        self.assertEqual(full[-3][5], "output_hi.weight")
        self.assertEqual(full[-2][:4], (g.ARGMAX, 256, 1, 1))
        upper, lower, perm, out, count, high, shortlist = full[-2][4]
        self.assertEqual((upper, lower), (full[-3][4][1], 0))
        self.assertEqual((out, count, high, shortlist), (plan.winners, 248320, 40960, 1))
        self.assertEqual((plan.arena[perm], plan.arena[perm+count-1]), (count-1, 0))
        self.assertEqual(full[-1], (18, 1, 1, 1, [out], None))

    def test_reject_incompatible_weights(self):
        for name, field, value in (
                ("nextn.hnorm", "kind", 1),
                ("nextn.enorm", "shape", (1, 2048)),
                ("nextn.eh_proj", "shape", (2048, 4096)),
                ("ffn_gate_inp", "kind", 8),
                ("ffn_down_exps", "shape", (512, 2048, 255)),
                ("ffn_up_exps", "kind", 67)):
            with self.subTest(name=name):
                stream, directory = _core()
                item = next(t for t in directory.tensors if t.name == "blk.40." + name + ".weight")
                setattr(item, field, value)
                with self.assertRaises(ValueError):
                    mtp._Draft(stream, directory, lambda: None).build()

    def test_reject_unsupported_attention_and_rotation(self):
        stream, directory = _core()
        directory.metadata["qwen4exp.attention.scale"] = 0.125
        with self.assertRaisesRegex(ValueError, "scale"):
            mtp._Draft(stream, directory, lambda: None)
        directory.metadata["qwen4exp.attention.scale"] = 1/16
        for k, v in (("version", 3), ("axis", "input-last-dimension"),
                     ("transform", "normalized-sylvester-walsh-hadamard"),
                     ("sign_mode", "identity"), ("block_size", 256),
                     ("weight_names", ["blk.40.attn_q.weight"])):
            directory.metadata["prism.hadamard." + k] = v
        with self.assertRaisesRegex(ValueError, "unrotated"):
            mtp._Draft(stream, directory, lambda: None)
