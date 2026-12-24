"""Independent post-seal replay of the Dory question-focus comparison."""

from statistics import median

import numpy as np

DIRECT = (1, 2, 4, 5, 6, 8)
PARENT = (0, 1, 2, 3, 4, 1, 2, 3, 4)
FOCUS = 7


def _validate(raw):
    predictions = raw["scores"]
    if (
        predictions.shape != (9, 8, 4, 2)
        or predictions.dtype != np.float32
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("Expected finite FP32 margins for nine paths")
    for key in ("ns", "peak", "baseline"):
        x = raw[key]
        if x.shape != (9, 8) or x.dtype != np.int64 or (x <= 0).any():
            raise ValueError(f"Invalid timing or memory capture: {key}")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Peak RSS below initial RSS")
    order = raw["order"]
    if order.shape != (8, 9) or order.dtype.kind not in "iu":
        raise ValueError("Invalid batch schedule")
    rng = np.random.default_rng(976302)
    for row in order:
        np.testing.assert_array_equal(row, rng.permutation(9))


def _decisions(scores):
    rng = np.random.default_rng(976301)
    codes = rng.permutation(8)
    layout = rng.permutation(32)
    counts = {
        k: np.zeros((9, 2), np.int64)
        for k in ("byType", "language", "corrected", "harmed")
    }
    for position, case in enumerate(layout):
        context, within = divmod(int(case), 4)
        question, language = divmod(within, 2)
        code = int(codes[context])
        conflict = question == (code >> 2)
        kind = 0 if conflict else 1
        batch, item = divmod(position, 4)
        for source in (0, 1):
            truth = source == (code & 1) if conflict else bool(code & 2)
            right = (scores[:, batch, item, source] > 0) == truth
            for arm, parent in enumerate(PARENT):
                counts["byType"][arm, kind] += right[arm]
                counts["language"][arm, language] += right[arm]
                counts["corrected"][arm, kind] += right[arm] and not right[parent]
                counts["harmed"][arm, kind] += right[parent] and not right[arm]
    counts["hits"] = counts["byType"].sum(axis=1)
    np.testing.assert_array_equal(counts["hits"], counts["language"].sum(axis=1))
    return {k: v.tolist() for k, v in counts.items()}


def _resources(raw, decisions):
    hits = decisions["hits"]
    batches = raw["ns"].tolist()
    total = [sum(row) for row in batches]
    peak = [max(row) for row in raw["peak"].tolist()]
    extra = [
        max(p - b for p, b in zip(high, start, strict=True))
        for high, start in zip(
            raw["peak"].tolist(), raw["baseline"].tolist(), strict=True
        )
    ]
    best = min(DIRECT, key=lambda i: (-hits[i], total[i], i))
    # Compare integer nanoseconds and bytes directly, including exact 5% ties.
    cost = (
        hits[FOCUS] > 0
        and hits[best] > 0
        and 20 * total[FOCUS] * hits[best] <= 21 * total[best] * hits[FOCUS]
        and 20 * peak[FOCUS] <= 21 * peak[best]
    )
    parent = PARENT[FOCUS]
    types = decisions["byType"]
    improved = hits[FOCUS] >= hits[parent] + 2 and all(
        types[FOCUS][i] >= types[parent][i] for i in (0, 1)
    )
    better = hits[FOCUS] > max(hits[i] for i in (0, *DIRECT))
    return {
        "seconds": [t / 1e9 for t in total],
        "medianSeconds": [median(row) / 1e9 for row in batches],
        "minSeconds": [min(row) / 1e9 for row in batches],
        "maxSeconds": [max(row) / 1e9 for row in batches],
        "perCorrect": [
            t / (h * 1e9) if h else None for t, h in zip(total, hits, strict=True)
        ],
        "peakMiB": [p / 2**20 for p in peak],
        "extraMiB": [x / 2**20 for x in extra],
        "bestDirect": best,
        "improved": improved,
        "moreCorrect": better,
        "cost": cost,
        "superior": improved and better and cost,
    }


def check(raw, summary):
    """Require agreement with every field of a decoded JSON score card."""
    _validate(raw)
    rebuilt = _decisions(raw["scores"])
    rebuilt.update(_resources(raw, rebuilt))
    if set(summary) != set(rebuilt):
        raise ValueError("Unexpected or missing focus summary fields")
    for key, expected in rebuilt.items():
        if key == "perCorrect":
            if len(summary[key]) != 9:
                raise ValueError("Expected nine per-hit costs")
            for x, y in zip(summary[key], expected, strict=True):
                if (x is None) != (y is None):
                    raise ValueError(
                        "Only paths without correct answers have null cost"
                    )
            expected = [x for x in expected if x is not None]
            actual = np.asarray([x for x in summary[key] if x is not None])
        else:
            actual = np.asarray(summary[key])
        ref = np.asarray(expected)
        if actual.shape != ref.shape:
            raise ValueError(f"Invalid summary shape: {key}")
        if ref.dtype.kind == "f":
            if actual.dtype.kind not in "iuf" or not np.isfinite(actual).all():
                raise ValueError(f"Invalid summary measurement: {key}")
            np.testing.assert_allclose(
                actual, ref, atol=1e-10, rtol=0, equal_nan=False, err_msg=key
            )
        else:
            if actual.dtype.kind != ref.dtype.kind:
                raise ValueError(f"Incorrect summary type: {key}")
            np.testing.assert_array_equal(actual, ref, err_msg=key)
    return {"reproduced": True, **rebuilt}
