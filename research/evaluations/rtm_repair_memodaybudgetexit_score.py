"""R8946. Measure the trade-offs of single-report and early-exit inference."""

import numpy as np
import rtm_repair_memodaybudgetexit_data as data

SHAPE = (2, 5, 64, 4)
COMPARISONS = ((1, 4), (3, 1), (3, 0), (3, 2), (2, 0))


def _binary(x, shape, key):
    if x.shape != shape or x.dtype.kind not in "biu" or not np.isin(x, (0, 1)).all():
        raise ValueError(f"Expected binary {key} with shape {shape}")
    return x


def _counts(raw, key, minimum=0):
    x = np.stack([row[key] for row in raw])
    if x.shape != SHAPE or x.dtype.kind not in "iu" or (x < minimum).any():
        raise ValueError(f"Invalid {key} measurements")
    return x


def _energy(raw):
    counters = np.stack([row["mJ"] for row in raw])
    if counters.shape != (2, 5, 8, 2) or counters.dtype.kind not in "iu":
        raise ValueError("Expected eight integer GPU energy intervals per path")
    start, end = np.moveaxis(counters, -1, 0)
    if (start < 0).any() or (end <= start).any():
        raise ValueError("Missing or nonincreasing GPU energy counter")
    # Subtract the cumulative counters before converting to joules.
    return [
        [sum(int(b) - int(a) for a, b in arm) for arm in model] for model in counters
    ]


def summarize(raw, lock, truth):
    """Compare actual hits, completed request times and device energy per hit."""
    if len(raw) != 2:
        raise ValueError("Expected both backbones")
    target = _binary(truth["target"], (64, 4), "target")
    pred = _binary(lock["pred"], SHAPE, "predictions")
    hits = (pred == target).sum((2, 3))
    if not hits.all():
        raise ValueError("No correct answers for a measured path")
    wall = np.stack([row["wallMs"] for row in raw])
    if (
        wall.shape != SHAPE
        or wall.dtype.kind not in "iuf"
        or not np.isfinite(wall).all()
        or (wall <= 0).any()
    ):
        raise ValueError("Expected positive finite request durations")
    total = wall.sum((2, 3), dtype=np.float64)
    p95 = np.quantile(wall, 0.95, axis=(2, 3), method="linear")
    peak = _counts(raw, "peakExtra").max((2, 3))
    tokens = _counts(raw, "tokens", minimum=1).sum((2, 3))
    _counts(raw, "stateBytes")
    early = _binary(np.stack([r["early"] for r in raw]), SHAPE, "exit indicators")
    mj = _energy(raw)
    per_hit = np.asarray(mj, dtype=np.float64) / (1000 * hits)
    goodput = 1000 * hits / total
    candidate, reference = np.asarray(COMPARISONS).T
    delta = hits[:, candidate] - hits[:, reference]
    rate_ratio = goodput[:, candidate] / goodput[:, reference]
    energy_ratio = per_hit[:, candidate] / per_hit[:, reference]
    passed = (
        (delta >= -2)
        & (rate_ratio >= 1.05)
        & (energy_ratio <= 0.95)
        & (p95[:, candidate] <= 1.03 * p95[:, reference])
        & (peak[:, candidate] <= 1.01 * peak[:, reference])
    )
    return {
        "hits": hits,
        "wallMs": total,
        "p95": p95,
        "peak": peak,
        "tokens": tokens,
        "exits": early.sum((2, 3)),
        "goodput": goodput,
        "joulesPerCorrect": per_hit,
        "deltaHits": delta,
        "goodputRatio": rate_ratio,
        "energyRatio": energy_ratio,
        "passed": passed,
    }


def report():
    qwen, gemma, lock = map(data.read, (8943, 8944, 8945))
    return {
        "run": 8946,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8941, 8946)],
        "comparisons": COMPARISONS,
        "layout": (
            "Model by single external, single internal, early external, early internal, "
            "dual conditional internal. Total wall time and per-request p95 in ms, "
            "maximum extra bytes, token and exit counts, correct/s and GPU J/correct. "
            "Comparisons are candidate then reference. Delta is the signed hit "
            "difference. Ratios divide candidate by reference."
        ),
    }, summarize((qwen, gemma), lock, data.labels())


if __name__ == "__main__":
    data.io.save(data.file(8946, "score"), *report())
