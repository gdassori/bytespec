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


if __name__ == "__main__":
    cpu = Path(sys.argv[1]) / "ggml/src/ggml-cpu/ggml-cpu.c"
    content = cpu.read_bytes()
    if sha256(content).hexdigest() != CPU_SHA:
        raise ValueError("Wrong CPU source digest")
    cpu.write_text(instrument(content.decode(), Path(__file__).with_name("trace.h").read_text()))
