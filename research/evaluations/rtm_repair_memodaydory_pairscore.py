"""Score the sealed CPU report-pair experiment and its untimed mean controls."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_pair import ARMS, REG, design, schedule

DIRECT = (1, 2, 4, 5)
ORIGINAL = (0, 1, 2, 3, 1, 2, 3)


def _validate(raw, constant, flip, layout):
    for key, value, shape in (
        ("constant", constant, (8,)),
        ("flip", flip, (8, 2)),
        ("layout", layout, (8, 4)),
    ):
        if value.shape != shape or value.dtype.kind not in "biu":
            raise ValueError(f"Invalid pair design: {key}")
        if key != "layout" and not np.isin(value, [0, 1]).all():
            raise ValueError(f"Expected binary {key}")
        if key in raw:
            np.testing.assert_array_equal(raw[key], value)
    if constant.sum() != 4:
        raise ValueError("Expected four affirmative and four negative invariant cases")
    np.testing.assert_array_equal(np.sort(layout.ravel()), np.arange(32))
    order = raw["order"]
    if order.shape != (8, 7) or order.dtype.kind not in "iu":
        raise ValueError("Expected eight randomized batches")
    np.testing.assert_array_equal(order, schedule())
    np.testing.assert_array_equal(np.sort(order, axis=1), np.tile(np.arange(7), (8, 1)))
    scores = raw["scores"]
    if (
        scores.shape != (7, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid paired FP32 margins")
    for name in ("ns", "peak", "baseline"):
        arr = raw[name]
        if arr.shape != (7, 8) or arr.dtype != np.int64 or (arr <= 0).any():
            raise ValueError(f"Invalid {name} capture")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Peak RSS is below initial RSS")


def _cost(raw, hits):
    """Compare against the most accurate direct arm, breaking ties by total time."""
    ns = raw["ns"]
    totals = [sum(map(int, batches)) for batches in ns]
    best = min(DIRECT, key=lambda j: (-int(hits[j]), totals[j]))
    peak = raw["peak"].max(1)
    extra = (raw["peak"] - raw["baseline"]).max(1)
    wall = np.asarray(totals, dtype=float) / 1e9
    per = np.divide(wall, hits, out=np.full_like(wall, np.nan), where=hits > 0)
    # Compare at the exact 1.05 cutoff without rounding ns or bytes.
    time_ok = (
        int(hits[6]) > 0
        and int(hits[best]) > 0
        and 20 * totals[6] * int(hits[best]) <= 21 * totals[best] * int(hits[6])
    )
    memory_ok = 20 * int(peak[6]) <= 21 * int(peak[best])
    return {
        "seconds": wall,
        "meanSeconds": wall / 8,
        "medianSeconds": np.median(ns, axis=1) / 1e9,
        "minSeconds": ns.min(1) / 1e9,
        "maxSeconds": ns.max(1) / 1e9,
        "perCorrect": per,
        "peakMiB": peak / 2**20,
        "extraMiB": extra / 2**20,
        "bestDirect": np.asarray(best),
        "timeOK": np.asarray(time_ok),
        "memoryOK": np.asarray(memory_ok),
        "cost": np.asarray(time_ok and memory_ok),
    }


def evaluate(raw, constant, flip, layout):
    """Axes after reordering are arm, context, conflict/invariant, EN/KO, A/B."""
    _validate(raw, constant, flip, layout)
    order = np.argsort(layout.ravel())
    scores = raw["scores"].reshape(7, 32, 2)[:, order].reshape(7, 8, 2, 2, 2)
    target = np.empty((8, 2, 1, 2), dtype=bool)
    target[:, 0, 0] = flip[:, :1] == np.arange(2)
    target[:, 1, 0] = constant[:, None] == 0
    prediction = scores > 0
    right = prediction == target

    def by_type(values):
        return values.sum((1, 3, 4))

    kinds = by_type(right)
    hits = kinds.sum(1)
    original = right[list(ORIGINAL)]
    improved = (kinds[6, 0] >= kinds[3, 0] + 2) & (kinds[6, 1] >= kinds[3, 1] - 1)
    better = (hits[6] > hits[[0, *DIRECT]]).all()
    timing = _cost(raw, hits)
    result = {
        "hits": hits,
        "byType": kinds,
        "language": right.sum((1, 2, 4)),
        "typeLanguage": right.sum((1, 4)),
        "corrected": by_type(right & ~original),
        "harmed": by_type(~right & original),
        "both": right.all(-1).sum((1, 3)),
        "same": (prediction[..., 0] == prediction[..., 1]).sum((1, 3)),
        "improved": improved,
        "moreCorrect": better,
        "superior": improved & better & timing["cost"],
        **timing,
    }
    # These symmetric score transforms have no measured latency or RSS.
    midpoint = scores.mean(-1, keepdims=True, dtype=np.float64)
    for key, fraction in (("half", 0.5), ("full", 1.0)):
        adjusted = by_type((scores - fraction * midpoint > 0) == target)
        counts = adjusted.sum(1)
        result[key + "Type"] = adjusted
        result[key + "Hits"] = counts
        result[key + "Caught"] = (counts[list(DIRECT)] >= hits[6]).any()
    result["caughtByDirect"] = result["halfCaught"] | result["fullCaught"]
    return result


def report(folder, digest):
    path = folder / "pair.json"
    raw = io.load(path, digest)
    meta = json.loads(path.read_text())
    if meta["registration"] != REG or tuple(meta["arms"]) != tuple(ARMS):
        raise ValueError("Unexpected pair experiment registration or arm order")
    return evaluate(raw, *design())


if __name__ == "__main__":
    result = report(Path(sys.argv[1]), sys.argv[2])
    payload = {k: v.tolist() for k, v in result.items()}
    # A path with no correct answers has undefined seconds per correct answer.
    payload["perCorrect"] = [
        v if np.isfinite(v) else None for v in payload["perCorrect"]
    ]
    print(json.dumps(payload, sort_keys=True, allow_nan=False))
