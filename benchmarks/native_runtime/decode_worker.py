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
NO_DRAFT = 0xFFFFFFFF
PROFILE_LIMIT = 4096


@contextmanager
def native(binary, core, table, *, verify=False):
    """Return a target step and a profile populated on clean shutdown."""
    import numpy as np

    mode = "--verify" if verify else "--decode"
    with subprocess.Popen([binary, core, mode, table], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        def frame():
            data = proc.stdout.read(FRAME)
            if len(data) != FRAME:
                raise RuntimeError("Incomplete native target reply")
            next_id, = struct.unpack_from("<I", data)
            hidden = np.frombuffer(data, dtype="<f4", offset=4).reshape(4, 2048)
            if next_id >= VOCAB or not np.isfinite(hidden).all():
                raise ValueError("Invalid native target reply")
            return next_id, hidden

        def step(token, proposal=None):
            if verify:
                data = struct.pack("<II", token, NO_DRAFT if proposal is None else proposal)
            elif proposal is None:
                data = struct.pack("<I", token)
            else:
                raise ValueError("Target-only step received a proposal")
            proc.stdin.write(data)
            proc.stdin.flush()
            first = frame()
            # A rejected candidate has no committed residual or bonus frame.
            return first, frame() if first[0] == proposal else None

        profile = {}
        raw = None
        try:
            yield step, profile
            proc.stdin.close()
            if proc.wait(timeout=10) or proc.stdout.read(1):
                raise RuntimeError("Invalid target shutdown")
            raw = proc.stderr.read(PROFILE_LIMIT + 1)
            if len(raw) > PROFILE_LIMIT or len(raw.splitlines()) != 1:
                raise ValueError("Expected one bounded native profile")
            record = json.loads(raw)
            if not isinstance(record, dict) or not record:
                raise ValueError("Invalid native profile")
            profile.update(record)
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if raw is None:
                raw = proc.stderr.read(PROFILE_LIMIT)
            if raw:
                print(raw[:PROFILE_LIMIT].decode("utf-8", errors="replace"), file=sys.stderr)
            raise


def measure(step, draft=None):
    """Time each target round, including draft prediction, IPC and prefix updates."""
    begin = perf_counter_ns()
    (token, hidden), _ = step(SEED)
    warm_ns = perf_counter_ns() - begin
    initial = token
    proposed, emitted, samples, target_ns = [], [], [], []
    accepted = 0
    start = perf_counter_ns()
    while len(emitted) < COUNT:
        before = perf_counter_ns()
        position = len(emitted)
        candidate = None
        # Only a pair can yield a bonus. Never speculate past the emission cap.
        if draft is not None and position + 1 < COUNT:
            candidate, _ = draft.step(token, hidden, position)
            if type(candidate) is not int or not 0 <= candidate < VOCAB:
                raise ValueError("Invalid draft token")
            proposed.append(candidate)
        target_start = perf_counter_ns()
        (token, hidden), bonus = step(token, candidate)
        target_ns.append(perf_counter_ns() - target_start)
        emitted.append(token)
        if (candidate == token) != (bonus is not None):
            raise RuntimeError("Target bonus inconsistent with greedy verification")
        if bonus is not None:
            # The accepted token pairs with the HC after consuming its predecessor.
            # Only the next prediction uses the HC after the accepted token.
            draft.prime(token, hidden, position + 1)
            accepted += 1
            token, hidden = bonus
            emitted.append(token)
        samples.append(perf_counter_ns() - before)
    elapsed = perf_counter_ns() - start
    arm = dict(tokens=emitted, step_ns=samples, target_ns=target_ns, elapsed_ns=elapsed,
               tok_s=COUNT * 1e9 / elapsed, warm_ns=warm_ns, first_token=initial)
    return arm, proposed, accepted


def run(binary, core, table, output):
    from speculative.qwen4_mtp_draft import MtpDraft

    with native(binary, core, table) as (step, profile):
        target, _, _ = measure(step)
    target["profile"] = profile
    # Preserve the independent control even if accelerator compilation fails.
    with (output / "target-control.json").open("x") as f:
        json.dump(target, f, allow_nan=False)
    start = perf_counter_ns()
    draft = MtpDraft(core, device="NPU")
    setup = perf_counter_ns() - start
    with native(binary, core, table, verify=True) as (step, profile):
        verified, proposed, accepted = measure(step, draft)
    verified["profile"] = profile
    if any(target[k] != verified[k] for k in ("first_token", "tokens")):
        raise RuntimeError("Greedy target parity failed")
    result = dict(schema_version=2, seed=SEED, cpu_threads=6, kv="fp32",
                  method="batch-two-depth-one", target=target, verified=verified,
                  proposed=proposed, accepted=accepted, npu=draft.details(), setup_ns=setup)
    with (output / "decode.json").open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    run(*(Path(arg) for arg in sys.argv[1:]))
