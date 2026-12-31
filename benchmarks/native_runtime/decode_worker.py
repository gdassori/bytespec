"""Compare Vulkan greedy decoding and Vulkan pair verification with an NPU draft."""
from contextlib import contextmanager
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from time import perf_counter_ns

SEED = 248044  # Qwen4 text document boundary
COUNT = 64
VOCAB = 248320
FRAME = 4 + 4 * 2048 * 4
NO_DRAFT = 0xFFFFFFFF
PROFILE_LIMIT = 4096


def diagnostics(stream, end):
    """Forward a bounded tail of driver warnings or native failures."""
    start = max(0, end - PROFILE_LIMIT)
    stream.seek(start)
    raw = stream.read(end - start)
    if raw:
        print(raw.decode("utf-8", errors="replace").rstrip("\n"), file=sys.stderr)


def read_profile(stream):
    """The native process writes its JSON profile after any loader warnings."""
    end = stream.seek(0, 2)
    # Include both the preceding separator and the optional final newline.
    start = max(0, end - PROFILE_LIMIT - 2)
    stream.seek(start)
    tail = stream.read(PROFILE_LIMIT + 2).removesuffix(b"\n")
    before, newline, line = tail.rpartition(b"\n")
    if not line or len(line) > PROFILE_LIMIT or (start and not newline):
        raise ValueError("Expected a bounded native profile")
    record = json.loads(line)
    if not isinstance(record, dict) or not record:
        raise ValueError("Invalid native profile")
    diagnostics(stream, start + len(before) + len(newline))
    return record


@contextmanager
def native(binary, core, table, *, verify=False, vulkan=False):
    """Return a target step and a profile populated on clean shutdown."""
    import numpy as np

    mode = "--verify" if verify else "--decode"
    if vulkan:
        mode = "--vulkan-verify"
    # Driver diagnostics can exceed pipe capacity before the first reply.
    with tempfile.TemporaryFile() as log, subprocess.Popen(
            [binary, core, mode, table], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=log) as proc:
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
            if not verify and proposal is not None:
                raise ValueError("Target-only step received a proposal")
            if verify or vulkan:
                data = struct.pack("<II", token, NO_DRAFT if proposal is None else proposal)
            else:
                data = struct.pack("<I", token)
            proc.stdin.write(data)
            proc.stdin.flush()
            first = frame()
            # A rejected candidate has no committed residual or bonus frame.
            return first, frame() if first[0] == proposal else None

        profile = {}
        try:
            yield step, profile
            proc.stdin.close()
            if proc.wait(timeout=60 if vulkan else 10) or proc.stdout.read(1):
                raise RuntimeError("Invalid target shutdown")
            profile.update(read_profile(log))
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            diagnostics(log, log.seek(0, 2))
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

    with native(binary, core, table, vulkan=True) as (step, profile):
        target, _, _ = measure(step)
    target["profile"] = profile
    # Preserve the independent control even if accelerator compilation fails.
    with (output / "target-control.json").open("x") as f:
        json.dump(target, f, allow_nan=False)
    start = perf_counter_ns()
    # The shortlist only affects proposals. Both target arms use the full head.
    draft = MtpDraft(core, device="NPU", high_tier_only=True)
    setup = perf_counter_ns() - start
    with native(binary, core, table, verify=True, vulkan=True) as (step, profile):
        verified, proposed, accepted = measure(step, draft)
    verified["profile"] = profile
    for index, (expected, actual) in enumerate(zip(
            [target["first_token"], *target["tokens"]],
            [verified["first_token"], *verified["tokens"]], strict=True)):
        if expected != actual:
            # Keep diagnostic IDs for replay. Never expose a throughput result
            # from a mismatched sequence as a completed decode.
            with (output / "parity-mismatch.json").open("x") as f:
                json.dump(dict(prediction_index=index, expected=expected, actual=actual,
                               proposed=proposed, first_token=verified["first_token"],
                               tokens=verified["tokens"]), f, allow_nan=False)
            raise RuntimeError(f"Greedy target parity failed at prediction {index}")
    result = dict(schema_version=3, seed=SEED, target_backend="vulkan", kv="fp32",
                  method="batch-two-depth-one", target=target, verified=verified,
                  proposed=proposed, accepted=accepted, npu=draft.details(), setup_ns=setup)
    with (output / "decode.json").open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    run(*(Path(arg) for arg in sys.argv[1:]))
