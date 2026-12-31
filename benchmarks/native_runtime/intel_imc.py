"""Optional system-wide Intel memory controller counts for short Linux windows.

Both controllers count all traffic, including unrelated activity. No sampling,
process attribution, multiplex extrapolation or idle subtraction is performed.
"""
import ctypes as ct
from fractions import Fraction
import os
from pathlib import Path
import re
import struct
import sys
import time


_SYS = Path("/sys")
_SCOPE = "system_wide_imc"
_READING = struct.Struct("<QQQ")  # count, time_enabled, time_running


def _text(path):
    with path.open("rb") as stream:
        raw = stream.read(4097)
    if not raw or len(raw) > 4096:
        raise ValueError("metadata")
    return raw.decode("ascii").strip()


def _cpus(path):
    result = set()
    for term in _text(path).split(","):
        if not re.fullmatch(r"[0-9]{1,4}(-[0-9]{1,4})?", term):
            raise ValueError("cpulist")
        first, _, last = term.partition("-")
        lo, hi = int(first), int(last or first)
        if lo > hi or lo in result or (result and lo < max(result)):
            raise ValueError("cpulist")
        result.update(range(lo, hi + 1))
    return result


def _config(pmu, alias):
    # Only accept the two Intel free-running PMU fields in their advertised
    # config positions. No raw event number comes from a benchmark request.
    config, seen = 0, set()
    for term in alias.split(","):
        match = re.fullmatch(r"(event|umask)=(0x[0-9a-fA-F]{1,2}|[0-9]{1,3})", term)
        if not match or match[1] in seen:
            raise ValueError("alias")
        field, value = match.groups()
        shift = 0 if field == "event" else 8
        if _text(pmu / "format" / field) != f"config:{shift}-{shift+7}":
            raise ValueError("format")
        number = int(value, 16 if value.startswith("0x") else 10)
        if number > 255:
            raise ValueError("field")
        config |= number << shift
        seen.add(field)
    if len(seen) != 2:
        raise ValueError("alias")
    return config


def _events():
    online = _cpus(_SYS / "devices/system/cpu/online")
    events, types = [], set()
    for index in (0, 1):
        pmu = _SYS / "bus/event_source/devices" / f"uncore_imc_free_running_{index}"
        cpus = online & _cpus(pmu / "cpumask")
        text = _text(pmu / "type")
        if not cpus or not re.fullmatch(r"[0-9]{1,10}", text):
            raise ValueError("pmu")
        kind = int(text)
        if not 6 <= kind < 2**32 or kind in types:
            raise ValueError("pmu")
        types.add(kind)
        for name in ("data_read", "data_write"):
            path = pmu / "events" / name
            config = _config(pmu, _text(path))
            unit = _text(path.with_suffix(".unit"))
            scale = _text(path.with_suffix(".scale"))
            if unit != "MiB" or not re.fullmatch(r"[0-9]{1,16}(\.[0-9]{1,24})?([eE][+-]?[0-9]{1,2})?", scale):
                raise ValueError("scale")
            size = Fraction(scale) * 2**20
            if size.denominator != 1 or not 0 < size <= 2**20:
                raise ValueError("scale")
            events.append(dict(pmu=pmu.name, event=name, cpu=min(cpus), type=kind,
                               config=config, scale=float(scale), unit=unit, bytes_per_count=int(size)))
        if events[-1]["config"] == events[-2]["config"]:
            raise ValueError("duplicate event")
    return events


def _open(event):
    # Linux x86-64 perf_event_attr v0. Counting only, with total enabled
    # and running times (read_format=3). pid=-1 selects the CPU-wide PMU.
    attr = struct.pack("<IIQQQQ24x", event["type"], 64, event["config"], 0, 0, 3)
    syscall = ct.CDLL(None, use_errno=True).syscall
    syscall.restype = ct.c_long
    fd = syscall(298, ct.c_char_p(attr), -1, event["cpu"], -1, 8)  # PERF_FLAG_FD_CLOEXEC
    if fd < 0:
        raise OSError(ct.get_errno(), "perf_event_open")
    return fd


def _disabled(reason, error=None):
    return dict(status="disabled", scope=_SCOPE, reason=reason, errno=getattr(error, "errno", None))


class Counter:
    """Open all four counters or close every descriptor on a partial failure."""

    def __init__(self):
        self._fds = []
        if sys.platform != "linux" or ct.sizeof(ct.c_void_p) != 8 or os.uname().machine != "x86_64":
            self.status = _disabled("unsupported_platform")
            return
        phase = "metadata"
        try:
            self._events = _events()
            phase = "perf_event_open"
            for event in self._events:
                self._fds.append(_open(event))
            self.status = dict(status="ok", scope=_SCOPE)
        except (OSError, ValueError, AttributeError) as exc:
            self.close()
            self.status = _disabled(phase, exc)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        while self._fds:
            try:
                os.close(self._fds.pop())
            except OSError:
                pass

    def snapshot(self):
        if not self._fds:
            return None
        try:
            start = time.monotonic_ns()
            readings = [_READING.unpack(os.read(fd, _READING.size)) for fd in self._fds]
            return start, readings
        except (OSError, struct.error) as exc:
            self.close()
            self.status = _disabled("read", exc)
            return None

    def delta(self, before, after):
        if before is None or after is None:
            return self.status if self.status["status"] == "disabled" else _disabled("closed")
        elapsed = after[0] - before[0]
        events = []
        for event, a, b in zip(self._events, before[1], after[1], strict=True):
            raw, enabled, running = (end - start for start, end in zip(a, b, strict=True))
            events.append(dict(event, raw=raw, enabled_ns=enabled, running_ns=running))
        window = dict(start_ns=before[0], elapsed_ns=elapsed, events=events)
        if elapsed <= 0 or any(e["raw"] < 0 or e["enabled_ns"] <= 0 or e["running_ns"] <= 0
                               or e["running_ns"] > e["enabled_ns"] for e in events):
            return dict(_disabled("invalid_delta"), **window)
        if any(e["running_ns"] != e["enabled_ns"] for e in events):
            return dict(_disabled("multiplexed"), **window)
        for direction in ("read", "write"):
            total = sum(e["raw"] * e["bytes_per_count"] for e in events if e["event"] == "data_" + direction)
            window[direction + "_bytes"] = total
            window[direction + "_mib"] = total / 2**20
        return dict(status="ok", scope=_SCOPE, **window)
