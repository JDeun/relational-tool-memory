"""R8978. Score alignment on the shared worlds and the one timed mixed world."""

import numpy as np
import rtm_repair_memodayalignment_data as data
from rtm_repair_memodaybudgetexit_score import _binary

SEED = 897305
ALIGNED = 2
DIRECT = (3, 4)


def _paired(hits, weights):
    net = hits[..., ALIGNED, None] - hits
    means = net.swapaxes(-1, -2) @ weights.T / 128
    ci = np.moveaxis(np.quantile(means, [0.025, 0.975], axis=-1), 0, -1)
    return net.mean(2), ci


def _cost(raw, hits, strong):
    if len(raw) != 2 or not hits.all():
        raise ValueError("Expected two backbones and positive timed hits for each path")
    shape = (2, 6, 64, 4)
    wall = np.stack([row["wallMs"] for row in raw])
    if (
        wall.shape != shape
        or wall.dtype.kind not in "fiu"
        or not np.isfinite(wall).all()
        or (wall <= 0).any()
    ):
        raise ValueError("Expected positive finite request times")
    total = wall.sum((2, 3), dtype=np.float64)
    p95 = np.quantile(wall, 0.95, axis=(2, 3), method="linear")
    peak = np.stack([row["peakExtra"] for row in raw])
    if peak.shape != shape or peak.dtype.kind not in "iu" or (peak < 0).any():
        raise ValueError("Invalid extra allocation counts")
    peak = peak.max((2, 3))
    counters = np.stack([row["mJ"] for row in raw])
    if counters.shape != (2, 6, 8, 2) or counters.dtype.kind not in "iu":
        raise ValueError("Expected eight measured energy intervals per path")
    start, end = np.moveaxis(counters, -1, 0)
    if (start < 0).any() or (end <= start).any():
        raise ValueError("Invalid cumulative energy readings")
    # Preserve small increments even when the cumulative counter is large.
    mj = (end - start).sum(-1, dtype=np.float64)
    joules = mj / (1000 * hits)
    goodput = 1000 * hits / total
    efficient = strong.copy()
    for k in DIRECT:
        efficient &= (
            (goodput[:, ALIGNED] > goodput[:, k])
            & (p95[:, ALIGNED] <= p95[:, k])
            & (peak[:, ALIGNED] <= peak[:, k])
            & (joules[:, ALIGNED] <= joules[:, k])
        )
    return {
        "timedHits": hits,
        "wallMs": total,
        "p95": p95,
        "peak": peak,
        "goodput": goodput,
        "joulesPerCorrect": joules,
        "efficient": efficient,
    }


def summarize(raw, lock, truth):
    shape = (2, 3, 128, 6, 64)
    choice = _binary(lock["choice"], shape, "source choice")
    pred = _binary(lock["pred"], (*shape, 4), "report prediction")
    source = _binary(truth["source"], (3, 128, 64), "source")
    target = _binary(truth["target"], (3, 128, 64, 4), "target")
    source_hits = (choice == source[None, :, :, None]).sum(-1)
    hits = (pred == target[None, :, :, None]).sum((-2, -1))
    draws = np.random.default_rng(SEED).integers(128, size=(4096, 128))
    weights = np.zeros_like(draws)
    np.add.at(weights, (np.arange(4096)[:, None], draws), 1)
    delta_source, ci_source = _paired(source_hits, weights)
    delta, ci = _paired(hits, weights)
    beats = (
        (delta_source >= 0.5)
        & (ci_source[..., 0] > 0)
        & (delta >= 1)
        & (ci[..., 0] > 0)
    )
    passed = beats[..., :2].all(-1)
    strong = passed & beats[..., DIRECT].all(-1)
    return {
        "sourceHits": source_hits,
        "hits": hits,
        "meanSource": source_hits.mean(2),
        "meanHits": hits.mean(2),
        "deltaSource": delta_source,
        "delta": delta,
        "ciSource": ci_source,
        "ci": ci,
        "passed": passed,
        "strong": strong,
        **_cost(raw, hits[:, 1, 0], strong[:, 1]),
    }


def report():
    seeds = data.read(8973)["seeds"]
    raw = [data.read(n) for n in (8975, 8976)]
    lock = data.read(8977)
    return {
        "run": 8978,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8948, 8973, 8975, 8976, 8977)],
        "seed": SEED,
        "arms": data.ARMS,
        "regimes": data.REGIMES,
        "layout": (
            "Model, regime, world, method. Alignment minus each path in correct "
            "sources and answers, paired across worlds. Timed results use only "
            "mixed world zero. Wall time and request p95 in ms, peak extra bytes, "
            "correct answers per second and GPU joules per correct answer. "
            "Costs exclude source selection, state preparation and SQL."
        ),
    }, summarize(raw, lock, data.labels(seeds))


if __name__ == "__main__":
    data.io.save(data.file(8978, "score"), *report())
