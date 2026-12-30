"""Insert timing at one checked ggml dispatch boundary in an ephemeral build."""
from hashlib import sha256
from pathlib import Path
import sys

CPU_SHA = "786b1bbe7360267e068d51895fd5b09daa168b1781cb353534b9734c51b1901b"
FUNC = "static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {"
CALL = "ggml_compute_forward(&params, node);"


def instrument(source, trace):
    if source.count(FUNC) != 1 or source.count(CALL) != 1:
        raise ValueError("Unexpected CPU dispatcher")
    wrapper = """do {
                if (bs_enabled) {
                    if (params.nth != 1 || params.ith != 0) abort();
                    const uint64_t bs_start = bs_clock();
                    ggml_compute_forward(&params, node);
                    bs_record(node, bs_clock() - bs_start);
                } else {
                    ggml_compute_forward(&params, node);
                }
            } while (0);"""
    return source.replace(FUNC, trace + "\n" + FUNC).replace(CALL, wrapper)


DOT_SHA = "460eb06c71bdf6c1931f42e6f1b296967cf168de3dbecab6935eaa51e8d72dc3"
DOT = "void ggml_vec_dot_u27_1_q8_0("


def specialize(source, kernel, tests):
    """Keep the pinned reduction and unpack operation identical to the release."""
    if source.count(DOT) != 1 or kernel.count("/* BS_UNPACK */") != 1:
        raise ValueError("Unexpected x86 U27_1 layout")
    start = source.index(DOT)
    end = source.index("\n}", start) + 2
    stock = source[start:end]
    code = stock.index("const fork_v32 q =")
    unpack = stock[code:stock.index(";", code) + 1]
    if unpack.count("FORK_PART3(") != 3:
        raise ValueError("Changed U27_1 unpacker")
    stock = stock.replace(DOT, "static void bs_u27_stock(")
    return (source[:start] + stock + "\n" + kernel.replace("/* BS_UNPACK */", unpack)
            + "\n" + tests + source[end:])


if __name__ == "__main__":
    cpu = Path(sys.argv[1]) / "ggml/src/ggml-cpu/ggml-cpu.c"
    content = cpu.read_bytes()
    if sha256(content).hexdigest() != CPU_SHA:
        raise ValueError("Wrong CPU source digest")
    root = Path(__file__).parent
    trace = (root / "trace.h").read_text()
    dot = cpu.parent / "arch/x86/quants.c"
    original = dot.read_bytes()
    if sha256(original).hexdigest() != DOT_SHA:
        raise ValueError("Wrong x86 dot source digest")
    dot.write_text(specialize(original.decode(), (root / "u27.inc").read_text(),
                              (root / "u27_test.inc").read_text()))
    trace += "\nvoid bs_u27_select(const struct ggml_tensor *op);\n"
    patched = instrument(content.decode(), trace)
    hook = "if (bs_enabled) {"
    if patched.count(hook) != 1:
        raise ValueError("Unexpected trace hook")
    cpu.write_text(patched.replace(hook, """if (params.nth != 1 || params.ith != 0) abort();
                bs_u27_select(node);
                if (bs_enabled) {"""))
