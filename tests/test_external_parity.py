import copy
import unittest
from benchmarks.external_parity import compare


def trace(engine):
    return dict(schema_version=1, engine=engine, revision="a"*40,
                core_sha256="b"*64, ple_sha256="c"*64, tokenizer_sha256="d"*64,
                vocab_size=3, seed=[1, 0], rows=[
                    dict(position=1, forced_next=2, logits=[0., 1., 2.]),
                    dict(position=2, forced_next=1, logits=[2., 2., -1.])])


class ParityTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = trace("bytespec"), trace("external-oracle")

    def compare(self, atol=0., rtol=0.):
        return compare(self.a, self.b, atol=atol, rtol=rtol, expected_rows=2)

    def test_exact_and_tie(self):
        result = self.compare()
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["rows"][1]["native_top1"], 0)

    def test_same_token_wrong_logits(self):
        self.a["rows"][0]["logits"][0] = -1.
        self.assertEqual(self.compare()["status"], "fail")

    def test_near_tie_different_token(self):
        self.a["rows"][1]["logits"][1] += .001
        self.assertEqual(self.compare(atol=.01)["status"], "fail")

    def test_tolerance(self):
        self.a["rows"][0]["logits"][2] += .001
        self.assertEqual(self.compare(rtol=.001)["status"], "pass")

    def test_provenance(self):
        for key in ("core_sha256", "ple_sha256", "tokenizer_sha256"):
            with self.subTest(key=key):
                self.b = copy.deepcopy(trace("external-oracle"))
                self.b[key] = "e"*64
                with self.assertRaises(ValueError):
                    self.compare()

    def test_prefix(self):
        self.b["rows"][0]["forced_next"] = 0
        with self.assertRaises(ValueError):
            self.compare()

    def test_incomplete(self):
        self.b["rows"].pop()
        with self.assertRaises(ValueError):
            self.compare()

    def test_both_truncated(self):
        self.a["rows"].pop()
        self.b["rows"].pop()
        with self.assertRaises(ValueError):
            self.compare()

    def test_invalid_rows(self):
        for field, value in [("position", True), ("position", 8), ("forced_next", True),
                             ("logits", [0., 1.]), ("logits", [0., 1., float("nan")]),
                             ("logits", [0., 1., True])]:
            with self.subTest(field=field, value=value):
                self.b = trace("external-oracle")
                self.b["rows"][0][field] = value
                with self.assertRaises(ValueError):
                    self.compare()

    def test_bad_tolerance(self):
        for value in (float("inf"), -1, True):
            with self.assertRaises(ValueError):
                self.compare(atol=value)


if __name__ == "__main__":
    unittest.main()
