"""GPU-wide NVML energy intervals and synchronized per-batch timing."""

import ctypes as ct
import gc
import time

import numpy as np
from rtm_repair_memodayprofile_clock import _batch_size, _cuda


class Counter:
    """Single-GPU cumulative millijoules since driver load, read only."""

    _device = None

    def _call(self, name, types=(), args=()):
        fn = getattr(self._lib, name)
        fn.argtypes, fn.restype = types, ct.c_int
        status = fn(*args)
        if status:
            raise RuntimeError(f"{name} failed with NVML status {status}")

    def __enter__(self):
        if self._device is not None:
            raise RuntimeError("Counter already active")
        self._lib = ct.CDLL("libnvidia-ml.so.1")
        self._call("nvmlInit_v2")
        try:
            n = ct.c_uint()
            self._call(
                "nvmlDeviceGetCount_v2", (ct.POINTER(ct.c_uint),), (ct.byref(n),)
            )
            if n.value != 1:
                raise RuntimeError("Expected exactly one NVML device")
            handle = ct.c_void_p()
            self._call(
                "nvmlDeviceGetHandleByIndex_v2",
                (ct.c_uint, ct.POINTER(ct.c_void_p)),
                (0, ct.byref(handle)),
            )
            if not handle.value:
                raise RuntimeError("Empty NVML handle")
            self._device = handle
        except BaseException:
            self._call("nvmlShutdown")
            raise
        return self

    def read(self):
        if self._device is None:
            raise RuntimeError("Inactive NVML counter")
        value = ct.c_ulonglong()
        self._call(
            "nvmlDeviceGetTotalEnergyConsumption",
            (ct.c_void_p, ct.POINTER(ct.c_ulonglong)),
            (self._device, ct.byref(value)),
        )
        return value.value

    def __exit__(self, *exc):
        self._device = None
        self._call("nvmlShutdown")


def _timed(cuda, device, fn, i):
    cuda.synchronize(device)
    cuda.reset_peak_memory_stats(device)
    base = cuda.memory_allocated(device)
    start_cpu = time.process_time_ns()
    start = time.monotonic_ns()
    days = fn(i)
    cuda.synchronize(device)
    wall = time.monotonic_ns() - start
    cpu = time.process_time_ns() - start_cpu
    peak = cuda.max_memory_allocated(device)
    if wall <= 0 or peak < base:
        raise ValueError("Invalid batch timing or CUDA peak")
    _batch_size(days, 8)
    return days, (wall / 1e6, cpu / 1e6, peak - base, peak)


def measure(entries, device):
    """Rotate four readers over four blocks. Each interval covers 64 requests."""
    if len(entries) != 4 or not all(map(callable, entries)):
        raise ValueError("Four reader functions required")
    cuda = _cuda(device)
    if cuda is None:
        raise ValueError("GPU energy measurement requires CUDA")
    plan = np.stack([np.roll([0, 1, 3, 2], -b) for b in range(4)])
    stats = np.empty((32, 4, 4), dtype=np.float64)
    pred = np.empty((32, 4, 8), dtype=np.int64)
    energy = np.empty((4, 4, 2), dtype=np.int64)
    spans = np.empty((4, 4), dtype=np.int64)
    last = 0
    enabled = gc.isenabled()
    gc.disable()
    try:
        with Counter() as counter:
            for i, row in enumerate(plan):
                for arm in row:
                    _batch_size(entries[arm](i), 8)
            for block, row in enumerate(plan):
                for arm in row:
                    cuda.synchronize(device)
                    before = counter.read()
                    start = time.monotonic_ns()
                    for i in range(8 * block, 8 * (block + 1)):
                        pred[i, arm], stats[i, arm] = _timed(
                            cuda, device, entries[arm], i
                        )
                    cuda.synchronize(device)
                    span = time.monotonic_ns() - start
                    after = counter.read()
                    if before <= 0 or before < last or after <= before or span <= 0:
                        raise RuntimeError("Invalid NVML interval or counter reset")
                    energy[block, arm] = before, after
                    spans[block, arm] = span
                    last = after
    finally:
        if enabled:
            gc.enable()
    return {
        "time": stats,
        "timedPred": pred,
        "plan": plan,
        "mJ": energy,
        "spanNs": spans,
    }
