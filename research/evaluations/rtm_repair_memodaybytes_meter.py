"""Sequential batch timing and process memory for isolated GB10 readers."""

import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def _proc(filename, names):
    """Return Linux procfs KiB fields in bytes, preserving missing values."""
    values = dict.fromkeys(names, -1)
    try:
        with Path("/proc/self", filename).open(encoding="utf-8", errors="replace") as f:
            for line in f:
                key, _, raw = line.partition(":")
                if key in values:
                    parts = raw.split()
                    if len(parts) == 2 and parts[1] == "kB" and parts[0].isdecimal():
                        values[key] = int(parts[0]) * 1024
    except OSError:
        pass
    return tuple(values.values())


def _memory():
    rss, peak = _proc("status", ("VmRSS", "VmHWM"))
    (pss,) = _proc("smaps_rollup", ("Pss",))
    return rss, pss, peak


def _gpu(stack):
    import torch

    try:
        from rtm_repair_memodayjoule_meter import Counter

        counter = stack.enter_context(Counter())
    except (ImportError, AttributeError, OSError, RuntimeError):
        counter = None
    return torch.cuda, counter


def _energy(counter):
    if counter is None:
        return -1
    try:
        return counter.read()
    except (AttributeError, OSError, RuntimeError):
        return -1


def measure(call, n, device):
    """Measure n consecutive eight-request batches, without loading or warmup.

    The enclosing duration includes gaps for allocator queries and bookkeeping.
    RSS high water covers the process lifetime. NVML measures the entire GPU,
    not the CPU or host. Missing counters and process samples use -1. CPU-only
    runs do not load torch or NVML and use zero for all CUDA allocations.
    """
    if (
        not callable(call)
        or isinstance(n, (bool, np.bool_))
        or not isinstance(n, (int, np.integer))
        or n <= 0
        or str(device) not in ("cpu", "cuda")
    ):
        raise ValueError("Expected a callable, positive batch count and cpu or cuda")
    n = int(n)
    pred = np.empty((n, 8), dtype=np.int64)
    wall = np.empty(n, dtype=np.float64)
    cpu = np.empty(n, dtype=np.float64)
    inc = np.zeros(n, dtype=np.int64)
    allocated = np.zeros(n, dtype=np.int64)
    reserved = np.zeros(n, dtype=np.int64)
    with ExitStack() as stack:
        cuda, counter = _gpu(stack) if str(device) == "cuda" else (None, None)
        if cuda is not None:
            cuda.synchronize(device)
        rss0, pss0, _ = _memory()
        before = _energy(counter) if counter is not None else -1
        start = time.monotonic_ns()
        for i in range(n):
            if cuda is not None:
                cuda.reset_peak_memory_stats(device)
                base = cuda.memory_allocated(device)
            cpu_start = time.process_time_ns()
            wall_start = time.monotonic_ns()
            days = call(i)
            if cuda is not None:
                cuda.synchronize(device)
            wall[i] = (time.monotonic_ns() - wall_start) / 1e6
            cpu[i] = (time.process_time_ns() - cpu_start) / 1e6
            if wall[i] <= 0 or cpu[i] < 0:
                raise RuntimeError("Invalid elapsed time")
            if cuda is not None:
                allocated[i] = cuda.max_memory_allocated(device)
                reserved[i] = cuda.max_memory_reserved(device)
                if not 0 <= base <= allocated[i] <= reserved[i]:
                    raise RuntimeError("Invalid CUDA allocator measurement")
                inc[i] = allocated[i] - base
            if (
                not isinstance(days, np.ndarray)
                or days.shape != (8,)
                or days.dtype != np.int64
                or np.any((days < 0) | (days > 7))
            ):
                raise ValueError("Expected eight int64 CPU day codes in [0, 7]")
            pred[i] = days
            del days
        elapsed = time.monotonic_ns() - start
        after = _energy(counter) if counter is not None else -1
        rss1, pss1, peak = _memory()
    if elapsed <= 0:
        raise RuntimeError("Invalid measurement span")
    joules = (after - before) / 1000 if 0 <= before < after else -1.0
    return {
        "pred": pred,
        "wallMs": wall,
        "cpuMs": cpu,
        "incBytes": inc,
        "allocated": allocated,
        "reserved": reserved,
        "rssStart": np.asarray(rss0, dtype=np.int64),
        "rssEnd": np.asarray(rss1, dtype=np.int64),
        "pssStart": np.asarray(pss0, dtype=np.int64),
        "pssEnd": np.asarray(pss1, dtype=np.int64),
        "rssPeak": np.asarray(peak, dtype=np.int64),
        "energyJ": np.asarray(joules, dtype=np.float64),
        "durationS": np.asarray(elapsed / 1e9, dtype=np.float64),
        "mJ": np.asarray([before, after], dtype=np.int64),
        "spanNs": np.asarray(elapsed, dtype=np.int64),
    }
