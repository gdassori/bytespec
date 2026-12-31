"""One short greedy Qwen4 sequence per arm. Launched by the guarded supervisor."""
from contextlib import contextmanager
import json
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter_ns

SEED = 248044  # Qwen4 text document boundary
COUNT = 64
VOCAB = 248320
FRAME = 4 + 4 * 2048 * 4


@contextmanager
def native(binary, core, table):
    """Exchange one uint32 token for a uint32 greedy token and FP32 pre-head HC."""
    import numpy as np

    with subprocess.Popen([binary, core, "--decode", table], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        def step(token):
            proc.stdin.write(struct.pack("<I", token))
            proc.stdin.flush()
            data = proc.stdout.read(FRAME)
            if len(data) != FRAME:
                raise RuntimeError("Incomplete native target reply")
            next_id, = struct.unpack_from("<I", data)
            hidden = np.frombuffer(data, dtype="<f4", offset=4).reshape(4, 2048)
            if next_id >= VOCAB or not np.isfinite(hidden).all():
                raise ValueError("Invalid native target reply")
            return next_id, hidden

        try:
            yield step
            proc.stdin.close()
            if proc.wait(timeout=10) or proc.stdout.read(1):
                raise RuntimeError("Invalid target shutdown")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def measure(step, draft=None):
    """Time accepted plus corrected emissions, including all interprocess copies.

    Depth one, sequential verification. The cached draft input is the committed
    token and previous target residual. A rejected proposal never enters K/V.
    """
    begin = perf_counter_ns()
    token, hidden = step(SEED)
    warm_ns = perf_counter_ns() - begin
    initial = token
    proposed, emitted, samples = [], [], []
    start = perf_counter_ns()
    for position in range(COUNT):
        before = perf_counter_ns()
        if draft is not None:
            candidate, _ = draft.step(token, hidden, position)
            if type(candidate) is not int or not 0 <= candidate < VOCAB:
                raise ValueError("Invalid draft token")
            proposed.append(candidate)
        expected, hidden = step(token)
        token = candidate if draft is not None and candidate == expected else expected
        emitted.append(token)
        samples.append(perf_counter_ns() - before)
    elapsed = perf_counter_ns() - start
    return dict(tokens=emitted, step_ns=samples, elapsed_ns=elapsed, tok_s=COUNT*1e9/elapsed,
                warm_ns=warm_ns, first_token=initial), proposed


def run(binary, core, table, output):
    from speculative.qwen4_mtp_draft import MtpDraft

    with native(binary, core, table) as step:
        target, _ = measure(step)
    # Preserve the independent control even if accelerator compilation fails.
    with (output / "target-control.json").open("x") as f:
        json.dump(target, f, allow_nan=False)
    start = perf_counter_ns()
    draft = MtpDraft(core, device="NPU")
    setup = perf_counter_ns() - start
    with native(binary, core, table) as step:
        verified, proposed = measure(step, draft)
    if any(target[k] != verified[k] for k in ("first_token", "tokens")):
        raise RuntimeError("Greedy target parity failed")
    accepted = sum(a == b for a, b in zip(proposed, verified["tokens"]))
    result = dict(schema_version=1, seed=SEED, cpu_threads=6, kv="fp32",
                  method="sequential-depth-one", target=target, verified=verified,
                  proposed=proposed, accepted=accepted, npu=draft.details(), setup_ns=setup)
    with (output / "decode.json").open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    run(*(Path(arg) for arg in sys.argv[1:]))
