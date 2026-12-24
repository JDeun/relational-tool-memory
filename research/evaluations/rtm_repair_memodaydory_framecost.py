"""Measure only the cost of materializing synthetic two-by-two address frames."""

import json
import platform
import tracemalloc
from time import perf_counter_ns

import numpy as np
from rtm_repair_memodaydory_frame import addresses, grid, polar


def timing(batch=1728, rounds=101):
    if batch < 3 or batch > 1728 or rounds < 2:
        raise ValueError("Invalid batch size or repetition count")
    raw = addresses(grid())[:batch]
    ops = (np.copy, polar)
    ref = tuple(f(raw) for f in ops)
    np.testing.assert_allclose(
        ref[1] @ ref[1].transpose(0, 2, 1),
        np.broadcast_to(np.eye(2), raw.shape),
        atol=1e-14,
    )
    for _ in range(5):
        for f in ops:
            f(raw)
    rng = np.random.default_rng(977501)
    order = np.stack([rng.permutation(2) for _ in range(rounds)])
    ns = np.zeros_like(order)
    for i, perm in enumerate(order):
        for j in perm:
            op = ops[j]
            start = perf_counter_ns()
            y = op(raw)
            ns[i, j] = perf_counter_ns() - start
            np.testing.assert_array_equal(y, ref[j], strict=True)
            del y
    memory = []
    for fn in ops:
        tracemalloc.start()
        try:
            out = fn(raw)
            _live, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        memory.append(peak)
        del out
    return {
        "synthetic": True,
        "machine": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "operations": ["copy", "polar"],
        "pairs": batch,
        "rounds": rounds,
        "warmup": 5,
        "seed": 977501,
        "raw_ns": ns.tolist(),
        "order": order.tolist(),
        "median_ns": np.median(ns, axis=0).tolist(),
        "p95_ns": np.percentile(ns, 95, axis=0, method="higher").tolist(),
        "array_bytes_per_frame": raw[0].nbytes,
        "result_bytes": raw.nbytes,
        "tracemalloc_peak_bytes": memory,
    }


if __name__ == "__main__":
    print(json.dumps(timing(), sort_keys=True, allow_nan=False))
