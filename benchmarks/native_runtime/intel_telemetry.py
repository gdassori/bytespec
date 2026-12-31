"""Read-only Linux telemetry for the Intel target, outside timed token steps."""
from pathlib import Path
import re
import time


_RENDER = "renderD128"
_IMC_EVENTS = frozenset(("cas_count_read", "cas_count_write", "data_read", "data_write",
                         "data_total", "data_reads", "data_writes"))


def _card(drm):
    """Match the PCI device inode. Card numbers need not start at zero."""
    render_device = drm / _RENDER / "device"
    match = None
    try:
        if not render_device.is_dir():
            return None
        for entry in drm.iterdir():
            if not re.fullmatch(r"card[0-9]+", entry.name):
                continue
            try:
                if not (entry / "device").samefile(render_device):
                    continue
            except OSError:
                continue
            if match is not None:
                return None  # Ambiguous binding. Do not attribute either clock.
            match = entry
    except OSError:
        return None
    return match


def _clock(card, field):
    if card is None:
        return None
    for path in (card / f"gt/gt0/rps_{field}_freq_mhz", card / f"gt_{field}_freq_mhz"):
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


def _number(path):
    if path is None:
        return None
    try:
        with path.open("rb") as stream:
            raw = stream.read(32)
    except OSError:
        return None
    return int(raw) if len(raw) < 32 and re.fullmatch(rb"\s*[0-9]{1,10}\s*", raw) else None


def _memory(proc):
    path = proc / "meminfo"
    try:
        if not path.is_file():
            return None
        with path.open("rb") as stream:
            for line in stream:
                if line.startswith(b"MemAvailable:"):
                    match = re.fullmatch(rb"MemAvailable:\s*([0-9]{1,18})\s+kB\s*", line)
                    return int(match[1]) if match else None
    except OSError:
        pass
    return None


def _imc(sys_root):
    """List advertised event aliases. None means unavailable, [] means absent."""
    try:
        devices = sorted((sys_root / "bus/event_source/devices").iterdir())
    except OSError:
        return None
    result = []
    for pmu in devices:
        if not re.fullmatch(r"uncore_imc(?:_free_running)?(?:_[0-9]+)?", pmu.name):
            continue
        try:
            if not pmu.is_dir():
                continue
            kind = _number(pmu / "type") if (pmu / "type").is_file() else None
        except OSError:
            kind = None
        try:
            events = sorted(event.name for event in (pmu / "events").iterdir()
                            if event.name in _IMC_EVENTS and event.is_file())
        except OSError:
            events = None
        result.append(dict(name=pmu.name, type=kind, events=events))
    return result


def summary(sys_root=Path("/sys")):
    """Identify GT clock sources and PMU metadata without opening any counters."""
    card = _card(sys_root / "class/drm")
    try:
        name = (sys_root / "class/drm" / _RENDER / "device/driver").readlink().name
    except OSError:
        name = None
    driver = name if name in ("i915", "xe") else None

    def source(field):
        path = _clock(card, field)
        return str(path.relative_to(sys_root)) if path else None

    return dict(render=_RENDER, driver=driver, card=card.name if card else None,
                gt_actual_source=source("act"), gt_requested_source=source("cur"),
                uncore_imc=_imc(sys_root))


def sample(sys_root=Path("/sys"), proc_root=Path("/proc")):
    """Read one untimed snapshot. A zero clock is distinct from a missing one."""
    when = time.monotonic_ns()
    card = _card(sys_root / "class/drm")
    return dict(monotonic_ns=when, gt_actual_mhz=_number(_clock(card, "act")),
                gt_requested_mhz=_number(_clock(card, "cur")),
                mem_available_kib=_memory(proc_root))
