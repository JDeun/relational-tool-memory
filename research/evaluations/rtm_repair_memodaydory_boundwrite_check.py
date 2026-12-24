"""Independent post-seal audit of the 17-path constrained writing study."""

from math import fsum

import numpy as np

PARENT = (0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 5, 6, 12, 12, 4, 5)
DIRECT = (1, 2, 4, 5, 7, 8, 10, 11, 15, 16)
CANDIDATE = 12
N = len(PARENT)


def _validate(raw):
    for key, dtype, shape in (
        ("scores", np.float32, (N, 8, 4, 2)),
        ("cosine", np.float64, (2, 8, 8)),
        ("normError", np.float64, (2, 8, 8)),
    ):
        x = raw[key]
        if x.shape != shape or x.dtype != dtype or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key} data")
    if (np.abs(raw["cosine"]) > 1 + 1e-6).any():
        raise ValueError("Direction cosine out of range")
    if (raw["normError"] < 0).any() or (raw["normError"] > 1e-5).any():
        raise ValueError("Direction control changed the movement budget")
    for key in ("lengths", "ns", "peak", "baseline"):
        x = raw[key]
        shape = (8 if key == "lengths" else N, 8)
        if x.shape != shape or x.dtype != np.int64 or (x <= 0).any():
            raise ValueError(f"Invalid {key} capture")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Peak below baseline RSS")
    order = raw["order"]
    if order.shape != (8, N) or order.dtype.kind not in "iu":
        raise ValueError("Invalid order")
    rng = np.random.default_rng(977102)
    for row in order:
        expected = np.arange(N)
        rng.shuffle(expected)
        np.testing.assert_array_equal(row, expected)


def _decisions(scores):
    from rtm_repair_memodaydory_mistake_prepare import design

    codes, layout = design(977101)
    np.testing.assert_array_equal(np.sort(codes), np.arange(8))
    np.testing.assert_array_equal(np.sort(layout.ravel()), np.arange(32))
    by_type, language, fixed, lost = np.zeros((4, N, 2), dtype=np.int64)
    for slot, case in enumerate(layout.ravel()):
        context, variant = divmod(int(case), 4)
        question, lang = divmod(variant, 2)
        code = int(codes[context])
        kind = int(question != (code >> 2))
        batch, pair = divmod(slot, 4)
        for side in (0, 1):
            yes = bool(code & 2) if kind else side == (code & 1)
            right = (scores[:, batch, pair, side] > 0) == yes
            # Enhanced direct controls are compared to their own fitted paths.
            before = right[list(PARENT)]
            by_type[:, kind] += right
            language[:, lang] += right
            fixed[:, kind] += right & ~before
            lost[:, kind] += before & ~right
    np.testing.assert_array_equal(by_type.sum(1), language.sum(1))
    np.testing.assert_array_equal(fixed - lost, by_type - by_type[list(PARENT)])
    return {
        "hits": by_type.sum(1).tolist(),
        "byType": by_type.tolist(),
        "language": language.tolist(),
        "corrected": fixed.tolist(),
        "harmed": lost.tolist(),
    }


def _resources(raw, counts):
    hits, by = counts["hits"], counts["byType"]
    rows = [sorted(row) for row in raw["ns"].tolist()]
    total = list(map(sum, rows))
    peak = list(map(max, raw["peak"].tolist()))
    extra = list(map(max, (raw["peak"] - raw["baseline"]).tolist()))
    best = min(DIRECT, key=lambda j: (-hits[j], total[j], j))
    c, parent = CANDIDATE, PARENT[CANDIDATE]
    # Keep the exact integer comparisons even at the 5% resource boundary.
    gates = {
        "improved": hits[c] >= hits[parent] + 2
        and all(by[c][j] >= by[parent][j] for j in (0, 1)),
        "abovePlain": hits[c] > hits[9],
        "moreCorrect": hits[c] > max(hits[j] for j in (0, *DIRECT)),
        "cost": min(hits[c], hits[best]) > 0
        and 20 * total[c] * hits[best] <= 21 * total[best] * hits[c]
        and 20 * peak[c] <= 21 * peak[best],
    }
    return {
        **gates,
        "superior": all(gates.values()),
        "relation": hits[c] > max(hits[13], hits[14]),
        "bestDirect": best,
        "seconds": [t / 1e9 for t in total],
        "perCorrect": [
            t / (h * 1e9) if h else None for t, h in zip(total, hits, strict=True)
        ],
        "minSeconds": [r[0] / 1e9 for r in rows],
        "maxSeconds": [r[7] / 1e9 for r in rows],
        "medianSeconds": [(r[3] + r[4]) / 2e9 for r in rows],
        "p95Seconds": [(7 * r[6] + 13 * r[7]) / 20e9 for r in rows],
        "peakMiB": [v / 2**20 for v in peak],
        "extraMiB": [v / 2**20 for v in extra],
        "cosineMean": [fsum(group.ravel()) / 64 for group in raw["cosine"]],
        "normMaxError": [float(group.max()) for group in raw["normError"]],
    }


def _compare(key, actual, expected):
    if key == "perCorrect":
        if len(actual) != N or any(
            (a is None) != (b is None) for a, b in zip(actual, expected, strict=True)
        ):
            raise ValueError("Only zero-hit paths have null per-hit cost")
        actual = [a for a in actual if a is not None]
        expected = [b for b in expected if b is not None]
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
    """Replay all scorecard fields after the physical capture has been sealed."""
    _validate(raw)
    result = _decisions(raw["scores"])
    result.update(_resources(raw, result))
    if set(result) != set(summary):
        raise ValueError("Unexpected or missing bound-write fields")
    for key, expected in result.items():
        _compare(key, summary[key], expected)
    return {"reproduced": True, **result}
