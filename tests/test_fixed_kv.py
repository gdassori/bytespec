"""Exercise the injected llama-bench test_gen with an offline API double."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from benchmarks.native_runtime.decode_session import CPU_CONTROL_SHA256


STUB = r"""
#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>

using llama_token = int32_t;
using llama_pos = int32_t;
enum { LLAMA_PROCESS_TYPE_DECODE = 1 };
struct llama_context {
    int pos = -1;
    int invalid = -1;
    bool pending = false;
    std::array<llama_token, 65> seen{};
};
struct common_batch {
    explicit common_batch(llama_context *) {}
    int token, pos;
    void clear() { pos = -1; }
    int add(int id, int p, int seq, bool output) {
        if (pos != -1 || seq != 0 || !output) return -1;
        token = id;
        pos = p;
        return 0;
    }
    common_batch * get() { return this; }
};
static uint64_t nanos = 0;
uint64_t get_time_ns() { return nanos; }
llama_context * llama_get_memory(llama_context * ctx) { return ctx; }
int llama_get_model(llama_context *) { return 0; }
int llama_model_get_vocab(int) { return 0; }
int llama_vocab_n_tokens(int) { return 248320; }
int llama_n_ctx_seq(llama_context *) { return 256; }
int llama_n_seq_max(llama_context *) { return 1; }
int llama_memory_seq_pos_min(llama_context * ctx, int) { return ctx->pos < 0 ? -1 : 0; }
int llama_memory_seq_pos_max(llama_context * ctx, int) { return ctx->pos; }
void llama_set_n_threads(llama_context *, int, int) {}
int llama_process(llama_context * ctx, int type, common_batch * batch) {
    if (ctx->pending || type != LLAMA_PROCESS_TYPE_DECODE ||
        batch->pos != ctx->pos + 1 || batch->pos > 64) return -1;
    ctx->seen[++ctx->pos] = batch->token;
    ctx->pending = true;
    nanos += 90;
    return 0;
}
const float * llama_get_logits_ith(llama_context * ctx, int row) {
    if (!ctx->pending || row != -1) return nullptr;
    ctx->pending = false;
    nanos += 10;
    static std::array<float, 248320> logits;
    logits.fill(-10.0f);
    logits[3] = logits[5] = 1.0f;
    if (ctx->pos == 64) logits.back() = 2.0f;
    if (ctx->pos == ctx->invalid) logits.back() = std::numeric_limits<float>::quiet_NaN();
    return logits.data();
}

#include "fixed_kv.cpp.inc"

int main() {
    llama_context ctx;
    if (!test_gen(&ctx, 1, 6) || ctx.pos != 0 || ctx.seen[0] != 248044) return 1;
    if (test_gen(&ctx, 64, 6)) return 2;
    ctx = {};
    if (test_gen(&ctx, 63, 6) || !test_gen(&ctx, 64, 6) || ctx.pending) return 3;
    for (int id : ctx.seen) printf("%d\n", id);
    for (int pos : {0, 64}) {
        ctx = {};
        ctx.invalid = pos;
        if (test_gen(&ctx, 64, 6)) return 4;
    }
}
"""


class FixedKVTests(unittest.TestCase):
    def test_fixed_prefix_and_full_argmax(self):
        include = Path(__file__).resolve().parents[1] / "benchmarks/tqwen"
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "fixed"
            subprocess.run(["c++", "-std=c++17", "-O2", "-ffast-math", "-Wall", "-Wextra", "-Werror",
                            "-I", include, "-x", "c++", "-", "-o", exe], input=STUB, text=True,
                           check=True, timeout=60)
            result = subprocess.run([exe], capture_output=True, text=True, check=True, timeout=30)
        seed, *inputs = map(int, result.stdout.splitlines())
        self.assertEqual(seed, 248044)
        self.assertEqual(sha256(struct.pack("<65I", *inputs, 913)).hexdigest(), CPU_CONTROL_SHA256)
        lines = [line for line in result.stderr.splitlines() if line.startswith("BYTESPEC_FIXED_KV ")]
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0].split(" ", 1)[1])
        self.assertEqual(record, dict(seed=seed, first_token=3, inputs=inputs,
                                      tokens=[3]*63 + [248319], warm_ns=100,
                                      elapsed_ns=6400, step_ns=[100]*64))
