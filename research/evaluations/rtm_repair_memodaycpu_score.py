"""R8655. Compare CPU character decisions to the same 256 timed arrivals."""

import numpy as np
import rtm_repair_memodaycpu_data as data


def summarize(raw, locked, graded):
    size = (data.REPEATS, 32)
    t, cpu = raw["wallNs"], raw["cpuNs"]
    if (
        any(x.shape != size or x.dtype != np.int64 or np.any(x <= 0) for x in (t, cpu))
        or raw["calls"] != 2 * 8 * (data.WARMUPS + t.size)
        or raw["weights"] <= 0
        or raw["headBytes"] <= 8 * (raw["weights"] + 1)
    ):
        raise ValueError("Unexpected CPU cost or timing record")
    pred, margin = raw["timedPred"], raw["margin"]
    if (
        pred.shape != (*size, 8)
        or margin.shape != pred.shape
        or not np.isfinite(margin).all()
        or pred.dtype != np.int64
        or margin.dtype != np.float64
    ):
        raise ValueError("Invalid CPU trace")
    ids = np.arange(256)
    order = raw["timedOrder"].ravel()
    if order.shape != (256,) or not np.array_equal(
        np.sort(order), np.repeat(np.arange(32), 8)
    ):
        raise ValueError("Invalid order schedule")
    baseline = locked["prediction"][0, 0, 8, ids, order]
    error = np.abs(margin.reshape(data.REPEATS, -1) - locked["score"][0, 0, 7, :256])
    if error.max() > 1e-10 or (pred.reshape(data.REPEATS, -1) != baseline).any():
        raise ValueError("CPU and reference decisions or scores differ")
    target = graded["target"][data.prior.permutation()[:256], order]
    hits = np.int64(np.count_nonzero(baseline == target))
    seconds = t.sum(axis=1) / 1e9
    mid = np.median(seconds)
    ratio = mid / (graded["cost_wallSum"][:, 0] / 1000)
    correct = hits / mid
    speed = correct / graded["cost_correctPerSecond"][:, 0]
    passed = (hits >= graded["cost_hits"][:, 0]) & (ratio <= 0.5) & (speed >= 2)
    return {
        "hits": hits,
        "seconds": seconds,
        "medianSeconds": mid,
        "cpuMsPerRequest": cpu.sum(axis=1) / (1e6 * 256),
        "correctPerSecond": correct,
        "batchMs": np.percentile(t, [50, 95]) / 1e6,
        "timeRatio": ratio,
        "correctRatio": speed,
        "passBoth": passed.all(),
        "marginError": error.max(),
    }


def report():
    raw = data.read(8654)
    for n in (8643, 8644):
        model = data.prior.read(n)
        np.testing.assert_array_equal(raw["timedOrder"], model["timedOrder"])
        if model["calls"] != 4 * 36 * 8 * 2:
            raise ValueError("Changed model SQL budget")
    out = summarize(raw, data.prior.read(8645), data.prior.read(8646))
    return {
        "run": 8655,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8643, 8644, 8645, 8646, 8654)],
        "layout": "Uncached lexical vs first-seed RTM on identical arrivals. Ratio denominators are Qwen and Gemma RTM respectively. Pooled batch times in ms.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8655, "score"), *report())
