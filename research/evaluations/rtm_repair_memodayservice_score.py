"""R8985. Account for measured serving costs across sixteen matched blocks."""

import numpy as np
import rtm_repair_memodayservice_data as data
from rtm_repair_memodaybudgetexit_score import _binary

SHAPE = (2, 4, 16)
ALIGNED = 1


def _metric(raw, key, suffix=(), kind="fiu", *, positive=False):
    x = np.stack([row[key] for row in raw])
    if (
        x.shape != SHAPE + suffix
        or x.dtype.kind not in kind
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (positive and (x == 0).any())
    ):
        raise ValueError(f"Invalid {key} measurements")
    return x


def summarize(raw, lock, truth):
    if len(raw) != 2:
        raise ValueError("Expected two measured backbones")
    target = truth["target"] if isinstance(truth, dict) else truth
    target = _binary(target, (16, 32), "target")
    pred = _binary(lock["pred"], (*SHAPE, 32), "predictions")
    hits = (pred == target).sum((2, 3))
    if not hits.all():
        raise ValueError("Undefined energy per correct answer")

    wall = _metric(raw, "wallMs", positive=True)
    first = _metric(raw, "firstMs", positive=True).astype(np.float64, copy=False)
    observe = _metric(raw, "observeMs")
    route = _metric(raw, "routeMs")
    if (first > wall).any() or (observe > wall).any() or (route > wall).any():
        raise ValueError("Block component time exceeds elapsed time")
    cpu = _metric(raw, "cpuMs")
    peak = _metric(raw, "peakExtra", kind="iu").max(-1)
    tokens = _metric(raw, "tokens", (32,), "iu", positive=True)
    early = _metric(raw, "early", (32,), "biu")
    if (early > 1).any():
        raise ValueError("Expected binary early exits")
    counters = _metric(raw, "mJ", (2,), "iu")
    start, end = np.moveaxis(counters, -1, 0)
    if (end <= start).any():
        raise ValueError("Missing or nonincreasing energy measurements")
    joules = (end - start).sum(-1, dtype=np.float64) / (1000 * hits)
    elapsed = wall.sum(-1, dtype=np.float64)
    goodput = 1000 * hits / elapsed
    p95 = np.quantile(first, 0.95, axis=-1, method="linear")
    efficient = np.ones(2, dtype=bool)
    for k in (2, 3):
        efficient &= (
            (hits[:, ALIGNED] >= hits[:, k])
            & (goodput[:, ALIGNED] > goodput[:, k])
            & (p95[:, ALIGNED] <= p95[:, k])
            & (peak[:, ALIGNED] <= peak[:, k])
            & (joules[:, ALIGNED] <= joules[:, k])
        )
    return {
        "hits": hits,
        "wallMs": elapsed,
        "p95": p95,
        "first": np.median(first, axis=-1),
        "observe": observe.mean(-1, dtype=np.float64),
        "route": route.mean(-1, dtype=np.float64),
        "cpuMs": cpu.sum(-1, dtype=np.float64),
        "peak": peak,
        "tokens": tokens.sum((2, 3)),
        "early": early.sum((2, 3)),
        "goodput": goodput,
        "joulesPerCorrect": joules,
        "efficient": efficient,
    }


def report():
    seeds = data.read(8980)["seeds"]
    raw = [data.read(n) for n in (8982, 8983)]
    lock = data.read(8984)
    return {
        "run": 8985,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8980, 8982, 8983, 8984)],
        "arms": data.ARMS,
        "layout": (
            "Model by path, sixteen blocks of 32 requests. Total wall and CPU ms, "
            "median and p95 first response ms, mean observation and routing ms, "
            "maximum extra bytes, total tokens and exits, correct answers per "
            "second and GPU joules per correct answer. Criteria apply to this run."
        ),
    }, summarize(raw, lock, data.labels(seeds)["target"])


if __name__ == "__main__":
    data.io.save(data.file(8985, "score"), *report())
