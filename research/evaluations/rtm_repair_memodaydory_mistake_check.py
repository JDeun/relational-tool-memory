"""Post-seal checks of paired outcomes and costs for the mistake study."""

import numpy as np

PARENT = (0, 1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 7, 8, 11)
DIRECT = (1, 2, 4, 5, 6, 8, 9, 10, 12)
CANDIDATE = 11
N = len(PARENT)


def _validate(raw):
    margins = raw["scores"]
    if (
        margins.shape != (N, 8, 4, 2)
        or margins.dtype != np.float32
        or not np.isfinite(margins).all()
    ):
        raise ValueError("Invalid FP32 endpoint array")
    for key in ("lengths", "ns", "peak", "baseline"):
        x = raw[key]
        shape = (8 if key == "lengths" else N, 8)
        if x.shape != shape or x.dtype != np.int64 or (x <= 0).any():
            raise ValueError(f"Invalid {key} capture")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Impossible peak RSS")
    order = raw["order"]
    if order.shape != (8, N) or order.dtype.kind not in "iu":
        raise ValueError("Invalid schedule")
    rng = np.random.default_rng(976903)
    expected = np.tile(np.arange(N), (8, 1))
    for row in expected:
        rng.shuffle(row)
    np.testing.assert_array_equal(order, expected)


def _decisions(scores):
    rng = np.random.default_rng(976902)
    codes = np.arange(8)
    slots = np.arange(32)
    rng.shuffle(codes)
    rng.shuffle(slots)
    # Each physical slot contains both source orientations of a question.
    by_type, language, corrected, harmed = np.zeros((4, N, 2), dtype=np.int64)
    for pair, case in zip(
        scores.reshape(N, 32, 2).transpose(1, 0, 2), slots, strict=True
    ):
        context, variant = divmod(int(case), 4)
        question, lang = divmod(variant, 2)
        code = int(codes[context])
        kind = int(question != (code >> 2))
        second = bool(code & 1)
        yes = (bool(code & 2),) * 2 if kind else (not second, second)
        right = (pair > 0) == yes
        previous = right[list(PARENT)]
        by_type[:, kind] += right.sum(1)
        language[:, lang] += right.sum(1)
        corrected[:, kind] += (right & ~previous).sum(1)
        harmed[:, kind] += (previous & ~right).sum(1)
    np.testing.assert_array_equal(by_type.sum(1), language.sum(1))
    np.testing.assert_array_equal(corrected - harmed, by_type - by_type[list(PARENT)])
    return {
        "hits": by_type.sum(1).tolist(),
        "byType": by_type.tolist(),
        "language": language.tolist(),
        "corrected": corrected.tolist(),
        "harmed": harmed.tolist(),
    }


def _resources(raw, decisions):
    hits, types = decisions["hits"], decisions["byType"]
    ordered = [sorted(row) for row in raw["ns"].tolist()]
    total = [sum(row) for row in ordered]
    peak = list(map(max, raw["peak"].tolist()))
    extra = list(map(max, (raw["peak"] - raw["baseline"]).tolist()))
    best = min(DIRECT, key=lambda i: (-hits[i], total[i], i))
    c, parent = CANDIDATE, PARENT[CANDIDATE]
    # Preserve integer precision for time, RSS and exact 5% ties.
    gates = {
        "improved": hits[c] >= hits[parent] + 2
        and all(types[c][j] >= types[parent][j] for j in (0, 1)),
        "moreCorrect": hits[c] > max(hits[0], hits[best]),
        "betterThanPrior": hits[c] > hits[3],
        "relation": hits[c] > hits[13],
        "cost": hits[c] > 0
        and hits[best] > 0
        and 20 * total[c] * hits[best] <= 21 * total[best] * hits[c]
        and 20 * peak[c] <= 21 * peak[best],
    }
    return {
        "seconds": [t / 1e9 for t in total],
        "medianSeconds": [(a[3] + a[4]) / 2e9 for a in ordered],
        "p95Seconds": [(7 * a[6] + 13 * a[7]) / 20e9 for a in ordered],
        "minSeconds": [a[0] / 1e9 for a in ordered],
        "maxSeconds": [a[-1] / 1e9 for a in ordered],
        "perCorrect": [
            t / (h * 1e9) if h else None for t, h in zip(total, hits, strict=True)
        ],
        "peakMiB": [x / 2**20 for x in peak],
        "extraMiB": [x / 2**20 for x in extra],
        "bestDirect": best,
        **gates,
        "superior": all(gates.values()),
    }


def _compare(key, actual, expected):
    if key == "perCorrect":
        if len(actual) != N or any(
            (x is None) != (y is None) for x, y in zip(actual, expected, strict=True)
        ):
            raise ValueError("Expected null cost only for zero hits")
        actual = [x for x in actual if x is not None]
        expected = [x for x in expected if x is not None]
    saved, ref = np.asarray(actual), np.asarray(expected)
    if saved.shape != ref.shape:
        raise ValueError(f"Incorrect shape for {key}")
    if ref.dtype.kind == "f":
        if saved.dtype.kind not in "iuf" or not np.isfinite(saved).all():
            raise ValueError(f"Invalid measurement for {key}")
        np.testing.assert_allclose(
            saved, ref, atol=1e-10, rtol=0, equal_nan=False, err_msg=key
        )
    else:
        if saved.dtype.kind != ref.dtype.kind:
            raise ValueError(f"Incorrect type for {key}")
        np.testing.assert_array_equal(saved, ref, err_msg=key)


def check(raw, summary):
    """Reproduce the full JSON scorecard from the sealed capture."""
    _validate(raw)
    result = _decisions(raw["scores"])
    result.update(_resources(raw, result))
    if set(result) != set(summary):
        raise ValueError("Missing or unexpected mistake summary fields")
    for key, expected in result.items():
        _compare(key, summary[key], expected)
    return {"reproduced": True, **result}
