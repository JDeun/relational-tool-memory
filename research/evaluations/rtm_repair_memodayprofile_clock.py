"""Matched timing of four delivery readers, including the return of CPU decisions."""

import gc
import time

import numpy as np


def _cuda(device):
    if str(device) == "cpu":
        return None
    if str(device).split(":")[0] != "cuda":
        raise ValueError("Expected a CUDA device or CPU test mode")
    import torch

    return torch.cuda


def _batch_size(days, size):
    if (
        not isinstance(days, np.ndarray)
        or days.ndim != 1
        or days.size == 0
        or days.dtype.kind not in "iu"
        or (size is not None and days.size != size)
        or (days < 0).any()
        or (days > 7).any()
    ):
        raise ValueError(
            "Expected equally sized CPU vectors of day indices 0 through 7"
        )
    return days.size


def measure(fns, schedule, device="cuda", warmups=4):
    """Warm up on a prefix, then measure every batch once per reader.

    Return times in canonical reader order with wall ms, CPU process ms,
    incremental peak bytes and total peak bytes, then the CPU predictions.
    Memory refers to the PyTorch CUDA allocator and is zero in CPU tests.
    """
    plan = np.asarray(schedule)
    if (
        len(fns) != 4
        or not all(callable(f) for f in fns)
        or plan.ndim != 2
        or plan.shape[1] != 4
        or not len(plan)
        or plan.dtype.kind not in "iu"
        or not (np.sort(plan, axis=1) == np.arange(4)).all()
    ):
        raise ValueError("Each batch must schedule all four readers exactly once")
    if (
        isinstance(warmups, bool)
        or not isinstance(warmups, (int, np.integer))
        or not 0 <= warmups <= len(plan)
    ):
        raise ValueError("Warmups must be a prefix of the schedule")
    cuda = _cuda(device)
    rows = plan.tolist()
    times = np.empty((len(rows), 4, 4), dtype=np.float64)
    predictions = None
    size = None
    enabled = gc.isenabled()
    gc.disable()
    try:
        for i, row in enumerate(rows[:warmups]):
            for arm in row:
                size = _batch_size(fns[arm](i), size)
        for i, row in enumerate(rows):
            for arm in row:
                fn = fns[arm]
                baseline = peak = 0
                if cuda is not None:
                    cuda.synchronize(device)
                    cuda.reset_peak_memory_stats(device)
                    baseline = cuda.memory_allocated(device)
                start_cpu = time.process_time_ns()
                start_wall = time.monotonic_ns()
                days = fn(i)
                if cuda is not None:
                    cuda.synchronize(device)
                wall = time.monotonic_ns() - start_wall
                cpu = time.process_time_ns() - start_cpu
                if cuda is not None:
                    peak = cuda.max_memory_allocated(device)
                    if peak < baseline:
                        raise ValueError("CUDA peak below starting allocation")
                times[i, arm] = wall / 1e6, cpu / 1e6, peak - baseline, peak
                size = _batch_size(days, size)
                if predictions is None:
                    predictions = np.empty((len(rows), 4, size), dtype=np.int64)
                predictions[i, arm] = days
                del days
    finally:
        if enabled:
            gc.enable()
    return times, predictions
