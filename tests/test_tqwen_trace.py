"""Exercise the actual instrumented dispatcher without loading model weights."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from benchmarks.tqwen import instrument as patch


class TraceTests(unittest.TestCase):
    def test_reject_changed_or_duplicate_sites(self):
        for source in ("", patch.FUNC, patch.FUNC + patch.CALL * 2, patch.FUNC * 2 + patch.CALL):
            with self.assertRaises(ValueError):
                patch.instrument(source, "")

    @unittest.skipUnless(shutil.which("cc"), "Needs a C compiler")
    def test_count_masked_experts_and_copy_names(self):
        source = """
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#define GGML_MAX_NAME 64
enum { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID, GGML_OP_GET_ROWS, GGML_TYPE_I32 };
struct ggml_compute_params { int nth, ith; };
struct ggml_tensor {
    int op, type, ne[4], nb[4];
    void *data;
    struct ggml_tensor *src[3], *view_src;
    char name[GGML_MAX_NAME];
};
static const char *ggml_type_name(int t) { (void)t; return "t3_2"; }
static const char *ggml_op_name(int t) { (void)t; return "MUL_MAT_ID"; }
""" + patch.FUNC + """
    (void)params;
    (void)tensor;
}
static void dispatch(struct ggml_tensor *node) {
    struct ggml_compute_params params = {1, 0};
    ggml_compute_forward(&params, node);
}
int main(void) {
    int ids[] = {3, -1, 2, -1};
    struct ggml_tensor id = {.ne={4,1,1,1}, .nb={4}, .type=GGML_TYPE_I32, .data=ids};
    struct ggml_tensor w = {.name="weights"};
    struct ggml_tensor op = {.op=GGML_OP_MUL_MAT_ID, .src={&w, NULL, &id}};
    bs_reset(0);
    dispatch(&op);
    assert(bs_finish() == 0);
    bs_reset(1);
    dispatch(&op);
    w.name[0] = 0;
    assert(bs_finish() == 1);
    const struct bs_event *e = bs_event_at(0);
    assert(e->slots == 4 && e->active == 2 && strcmp(e->weight, "weights") == 0);
    bs_reset(1);
    for (int i=0; i<32769; ++i) dispatch(&op);
    assert(bs_finish() < 0);
}
"""
        with tempfile.TemporaryDirectory() as d:
            binary = Path(d) / "check"
            trace = Path(patch.__file__).with_name("trace.h").read_text()
            subprocess.run(["cc", "-Wall", "-Wextra", "-Werror", "-x", "c", "-", "-o", str(binary)],
                           input=patch.instrument(source, trace), text=True, check=True)
            subprocess.run([str(binary)], check=True, timeout=5)
