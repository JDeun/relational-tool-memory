"""R8768. Response latency, accuracy and resources after fixing the source."""

import numpy as np
import rtm_repair_memodayserve_data as data
from rtm_repair_memodaytransfer_service import labels

BOOTSTRAP = 876304
_SHAPE = (2, 6, 64)
_PAIR = data.ARMS.index("internalPair")


def _quantiles(x):
    return np.moveaxis(np.quantile(x, [0.50, 0.95], axis=-1, method="linear"), 0, -1)


def _energy(raw):
    """Keep the unavailable sentinel when any of the eight intervals is invalid."""
    shape = (2, 6, 8, 2)
    counters = np.asarray(raw.get("mJ", np.full(shape, -1)))
    if counters.shape != shape or counters.dtype.kind not in "iuf":
        raise ValueError("Invalid energy counter trace")
    before, after = counters.astype(np.float64).transpose(3, 0, 1, 2)
    valid = (
        np.isfinite(before) & np.isfinite(after) & (before >= 0) & (after > before)
    ).all(axis=-1)
    valid[:, 0] = False
    return np.where(valid, (after - before).sum(axis=-1) / 1000, -1.0)


def _interval(wall):
    # Each of eight wording templates owns eight adjacent policies. Keep all
    # policies and both arrival modes together when resampling that template.
    totals = wall[:, _PAIR].reshape(2, 8, 8).sum(axis=-1)
    draws = np.random.default_rng(BOOTSTRAP).integers(8, size=(4096, 8))
    sequential, batch = totals[:, draws].sum(axis=-1)
    return np.quantile(batch / sequential, [0.025, 0.975])


def summarize(raw, pred, future, choice, target):
    """Aggregate one backbone. A policy supplies four completed reservations."""
    pred, future, choice, target = map(np.asarray, (pred, future, choice, target))
    for x, shape, n in (
        (pred, (*_SHAPE, 4), 8),
        (future, (64, 4, 2), 8),
        (choice, (64,), 2),
        (target, (64, 4), 8),
    ):
        if x.shape != shape or x.dtype != np.int64 or x.min() < 0 or x.max() >= n:
            raise ValueError("Unexpected locker or source codes")
    np.testing.assert_array_equal(
        raw["pred"], pred, strict=True, err_msg="locked answers"
    )
    if (future[..., 0] == future[..., 1]).any() or not (
        future == target[..., None]
    ).any(axis=-1).all():
        raise ValueError("Expected distinct offers including the true locker")
    chosen = np.where(choice[:, None] == 0, future[..., 0], future[..., 1])
    np.testing.assert_array_equal(
        pred[:, 0], np.stack([chosen, chosen]), err_msg="direct"
    )
    for key in (
        "wallMs",
        "cpuMs",
        "peakExtra",
        "cacheBytes",
        "tokens",
        "forwards",
        "completedMs",
    ):
        values = np.asarray(raw[key])
        shape = (*_SHAPE, 4) if key == "completedMs" else _SHAPE
        if values.shape != shape or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid measurement {key}")
    wall = raw["wallMs"]
    completed = raw["completedMs"]
    later = np.diff(completed[0], axis=-1)
    if (
        (completed <= 0).any()
        or not np.array_equal(completed[..., -1], wall)
        or (later < 0).any()
        or (np.diff(completed[1], axis=-1) != 0).any()
    ):
        raise ValueError("Invalid sequential or batch completion order")

    right = pred == target
    hits = right.sum(axis=(-1, -2))
    instructed = (pred == chosen).sum(axis=(-1, -2))
    source_hits = np.stack(
        [right[..., choice == k, :].sum(axis=(-1, -2)) for k in (0, 1)], axis=-1
    )
    sizes = 4 * np.bincount(choice, minlength=2)
    by_source = np.divide(
        source_hits, sizes, out=np.full(source_hits.shape, -1.0), where=sizes > 0
    )
    match = (pred[0] == pred[1]).sum(axis=(-1, -2))
    elapsed = wall.sum(axis=-1)
    cpu = raw["cpuMs"].sum(axis=-1)
    quantiles = _quantiles(wall)
    peak = raw["peakExtra"].max(axis=-1)
    goodput = 1000 * hits / elapsed
    joules = _energy(raw)
    per_correct = np.divide(
        joules, hits, out=np.full(joules.shape, -1.0), where=(joules > 0) & (hits > 0)
    )

    def superior(other):
        return (
            (hits[:, _PAIR] > hits[:, other])
            & (quantiles[:, _PAIR] <= quantiles[:, other]).all(axis=-1)
            & (peak[:, _PAIR] <= peak[:, other])
            & (goodput[:, _PAIR] > goodput[:, other])
        )

    faster = (
        (100 * (hits[0, _PAIR] - hits[1, _PAIR]) <= 256)
        & (100 * match[_PAIR] >= 99 * 256)
        & (quantiles[1, _PAIR] <= 0.75 * quantiles[0, _PAIR]).all()
        & (goodput[1, _PAIR] > goodput[0, _PAIR])
    )
    return {
        "hits": hits,
        "accuracy": hits / 256,
        "instructed": instructed,
        "chosenAccuracy": instructed / 256,
        "bySource": by_source,
        "match": match,
        "wallMs": elapsed,
        "wallQuantile": quantiles,
        "firstMs": _quantiles(completed[..., 0]),
        "nextMs": _quantiles(later.reshape(6, -1)),
        "cpuMs": cpu,
        "cpuPerOrderMs": cpu / 256,
        "peak": peak,
        "cachePeak": raw["cacheBytes"].max(axis=-1),
        "tokens": raw["tokens"].sum(axis=-1),
        "forwards": raw["forwards"].sum(axis=-1),
        "throughput": 256000 / elapsed,
        "goodput": goodput,
        "energyJ": joules,
        "joulesPerCorrect": per_correct,
        "timeRatio": np.asarray(elapsed[1, _PAIR] / elapsed[0, _PAIR]),
        "interval": _interval(wall),
        "faster": np.asarray(faster),
        "lean": np.asarray(faster & (peak[1, _PAIR] <= peak[0, _PAIR])),
        "directWin": superior(0),
        "explicitWin": superior(data.ARMS.index("explicitPair")),
    }


def report():
    obs, ep, lock = map(data.read, (8763, 8764, 8767))
    target = labels(876301)["target"]
    rows = [
        summarize(
            data.read(8765 + i), lock["pred"][i], obs["future"], ep["choice"], target
        )
        for i in range(2)
    ]
    return {
        "run": 8768,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8763, 8768)],
        "arms": data.ARMS,
        "bootstrap": BOOTSTRAP,
        "layout": (
            "Model, arrival mode, arm. Time in ms, memory in bytes. "
            "Quantiles p50 and p95 over policies, nextMs over sequential "
            "follow-up gaps only. bySource is truth accuracy grouped by "
            "chosen source. -1 indicates unavailable energy, undefined cost "
            "or empty group. Internal-pair interval resamples eight templates "
            "in pairs across modes for the batch/sequential total time ratio."
        ),
    }, {
        "target": target,
        "sourceCounts": 4 * np.bincount(ep["choice"], minlength=2),
        **{k: np.stack([row[k] for row in rows]) for k in rows[0]},
    }


if __name__ == "__main__":
    data.io.save(data.file(8768, "score"), *report())
