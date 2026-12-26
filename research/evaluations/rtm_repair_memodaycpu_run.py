"""R8654. Uncached CPU-only timing from raw policy and live SQL to returned day."""

import gc
import platform
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import rtm_repair_memodaycpu_data as data
from rtm_repair_memodaycpu_layer import fit, predict
from rtm_repair_memodaylatency_run import RuleFront
from rtm_repair_memodayselect_clock import design


def benchmark(public, ep):
    head = fit(public["train"], ep["label"])
    # Sizes of the tuple, dictionary, keys, coefficients and intercept only.
    size = sys.getsizeof(head) + sum(map(sys.getsizeof, head))
    size += sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in head[0].items())
    ids = np.arange(256).reshape(32, 8)
    order = design()[0]
    wall, cpu = np.empty((2, data.REPEATS, 32), dtype=np.int64)
    margin = np.empty((*wall.shape, 8))
    pred = np.empty(margin.shape, dtype=np.int64)
    positions = np.arange(8)

    def batch(i):
        notices, _, days = front.fetch(ids[i], order[i])
        scores = predict(head, notices)
        return scores, days[positions, (scores < 0).astype(np.int64)]

    with RuleFront(public, ep) as front:
        enabled = gc.isenabled()
        gc.disable()
        try:
            for i in range(data.WARMUPS):
                batch(i)
            for j, i in np.ndindex(wall.shape):
                t_cpu = time.process_time_ns()
                start = time.monotonic_ns()
                scores, values = batch(i)
                elapsed = time.monotonic_ns() - start
                spent = time.process_time_ns() - t_cpu
                wall[j, i], cpu[j, i] = elapsed, spent
                margin[j, i], pred[j, i] = scores, values
        finally:
            if enabled:
                gc.enable()
    if front.calls != 16 * (data.WARMUPS + wall.size):
        raise ValueError("Incorrect observation count")
    if np.any(wall <= 0) or np.any(cpu <= 0) or not np.isfinite(margin).all():
        raise ValueError("Invalid measurements")
    return {
        "timedOrder": order,
        "wallNs": wall,
        "cpuNs": cpu,
        "timedPred": pred,
        "margin": margin,
        "calls": np.int64(front.calls),
        "weights": np.int64(len(head[0])),
        "headBytes": np.int64(size),
    }


def run(root, out):
    samples = [
        data.io.load(root / data.prior.file(n, label).name, data.PINS[n])
        for n, label in ((8641, "data"), (8642, "extra"))
    ]
    raw = benchmark(*samples)
    data.io.save(
        out / data.file(8654, "run").name,
        {
            "run": 8654,
            "registration": data.REG,
            "sources": [data.PINS[8641], data.PINS[8642]],
            "device": "CPU",
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sqlite": sqlite3.sqlite_version,
            "warmups": data.WARMUPS,
            "repetitions": data.REPEATS,
            "batch": 8,
            "layout": "Monotonic wall and process CPU nanoseconds per batch. No model or result cache. Training and database provisioning excluded. CPU energy not metered.",
        },
        raw,
    )


if __name__ == "__main__":
    run(*(Path(s) for s in sys.argv[1:]))
