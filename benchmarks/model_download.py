"""Download a pinned weight file in bounded batches using one supervised curl process."""
from contextlib import ExitStack
import shutil
import tempfile

CHUNK = 64 * 1024**2
PARALLEL = 4
SCRATCH = CHUNK * PARALLEL


def curl_options(limit):
    return ["--fail", "--silent", "--location", "--proto", "=https",
            "--connect-timeout", "20", "--retry", "2", "--speed-limit", "1024",
            "--speed-time", "45", "--max-filesize", str(limit)]


def append_ranges(target, url, size, invoke, check, progress):
    """Append only complete ranges, then let the cache verify the entire SHA-256."""
    start = target.stat().st_size
    progress.update(initial_bytes=start, staged_bytes=start)
    while start < size:
        end = min(start + CHUNK * PARALLEL, size)
        command = ["curl", "-q", "--parallel", "--parallel-immediate",
                   "--parallel-max", str(PARALLEL), "--fail-early"]
        parts = []
        with ExitStack() as stack:
            for offset in range(start, end, CHUNK):
                length = min(CHUNK, end - offset)
                part = stack.enter_context(
                    tempfile.NamedTemporaryFile(dir=target.parent, prefix=".partial-")
                )
                if parts:
                    command.append("--next")
                # Each --next resets local options. Retry the individual GET to
                # its own seekable file if the response stream ends prematurely.
                command.extend(["--http1.1", "--retry-all-errors", *curl_options(length),
                                "--range", f"{offset}-{offset+length-1}",
                                "--write-out", "%{response_code}\\n", "-o", part.name, url])
                parts.append((part, length))
            codes = invoke(command).split()
            if codes != [b"206"] * len(parts):
                raise ValueError("Expected one partial content response per range")
            for part, length in parts:
                if part.seek(0, 2) != length:
                    raise ValueError("Incomplete model range")
                part.seek(0)
            with target.open("ab") as output:
                for part, _ in parts:
                    shutil.copyfileobj(part, output, length=4 * 1024**2)
                    progress["staged_bytes"] = output.tell()
                    check()
        start = target.stat().st_size
        if start != end:
            raise ValueError("Unexpected staged model size")
        print(f"Model transfer {start}/{size} bytes", flush=True)
