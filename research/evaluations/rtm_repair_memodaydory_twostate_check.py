"""Independent post-seal replay of the 13-path Dory two-state comparison."""

import numpy as np

PARENT = (0, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 4, 10)
DIRECT = (1, 2, 4, 5, 6, 8, 9, 11)
CANDIDATE = 10


def _validate(raw):
    scores = raw["scores"]
    if (
        scores.shape != (13, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite FP32 margins for thirteen paths")
    for key in ("ns", "peak", "baseline", "lengths"):
        x = raw[key]
        shape = (8, 8) if key == "lengths" else (13, 8)
        if x.shape != shape or x.dtype != np.int64 or (x <= 0).any():
            raise ValueError(f"Invalid capture field {key}")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Peak RSS below initial RSS")
    order = raw["order"]
    if order.shape != (8, 13) or order.dtype.kind not in "iu":
        raise ValueError("Invalid path schedule")
    rng = np.random.default_rng(976602)
    for batch in order:
        expected = np.arange(13)
        rng.shuffle(expected)
        np.testing.assert_array_equal(batch, expected)


def _decisions(scores):
    rng = np.random.default_rng(976601)
    codes, layout = np.arange(8), np.arange(32)
    rng.shuffle(codes)
    rng.shuffle(layout)
    counts = {
        key: np.zeros((13, 2), dtype=np.int64)
        for key in ("byType", "language", "corrected", "harmed")
    }
    for slot, case in enumerate(layout):
        context, variant = divmod(int(case), 4)
        question, language = divmod(variant, 2)
        code = int(codes[context])
        kind = int(question != (code >> 2))
        batch, item = divmod(slot, 4)
        for side in (0, 1):
            yes = bool(code & 2) if kind else side == (code & 1)
            right = (scores[:, batch, item, side] > 0) == yes
            before = right[list(PARENT)]
            counts["byType"][:, kind] += right
            counts["language"][:, language] += right
            counts["corrected"][:, kind] += right & ~before
            counts["harmed"][:, kind] += before & ~right
    counts["hits"] = counts["byType"].sum(1)
    np.testing.assert_array_equal(counts["hits"], counts["language"].sum(1))
    np.testing.assert_array_equal(
        counts["corrected"] - counts["harmed"],
        counts["byType"] - counts["byType"][list(PARENT)],
    )
    return {key: value.tolist() for key, value in counts.items()}


def _resources(raw, decisions):
    hits, types = decisions["hits"], decisions["byType"]
    rows = [sorted(row) for row in raw["ns"].tolist()]
    totals = [sum(row) for row in rows]
    peaks = [max(row) for row in raw["peak"].tolist()]
    extra = [max(row) for row in (raw["peak"] - raw["baseline"]).tolist()]
    best = min(DIRECT, key=lambda i: (-hits[i], totals[i], i))
    c = CANDIDATE
    parent = PARENT[c]
    improved = hits[c] >= hits[parent] + 2 and all(
        types[c][k] >= types[parent][k] for k in (0, 1)
    )
    better = hits[c] > max(hits[i] for i in (0, *DIRECT))
    specific = hits[c] > hits[7]
    relation = hits[c] > hits[12]
    # Python integers preserve the exact 5% thresholds even for long runs.
    cost = (
        hits[c] > 0
        and hits[best] > 0
        and 20 * totals[c] * hits[best] <= 21 * totals[best] * hits[c]
        and 20 * peaks[c] <= 21 * peaks[best]
    )
    return {
        "seconds": [t / 1e9 for t in totals],
        "medianSeconds": [(r[3] + r[4]) / 2e9 for r in rows],
        # With eight batches, the linear 95th percentile is at index 6.65.
        "p95Seconds": [(7 * r[6] + 13 * r[7]) / 20e9 for r in rows],
        "minSeconds": [r[0] / 1e9 for r in rows],
        "maxSeconds": [r[-1] / 1e9 for r in rows],
        "perCorrect": [
            t / (h * 1e9) if h else None for t, h in zip(totals, hits, strict=True)
        ],
        "peakMiB": [p / 2**20 for p in peaks],
        "extraMiB": [x / 2**20 for x in extra],
        "bestDirect": best,
        "improved": improved,
        "moreCorrect": better,
        "specific": specific,
        "relation": relation,
        "cost": cost,
        "superior": improved and better and cost and specific and relation,
    }


def check(raw, summary):
    """Verify all decoded summary fields. Raw capture metadata is left untouched."""
    _validate(raw)
    rebuilt = _decisions(raw["scores"])
    rebuilt.update(_resources(raw, rebuilt))
    if set(summary) != set(rebuilt):
        raise ValueError("Unexpected or missing two-state summary fields")
    for key, expected in rebuilt.items():
        actual = summary[key]
        if key == "perCorrect":
            if len(actual) != 13 or any(
                (x is None) != (y is None)
                for x, y in zip(actual, expected, strict=True)
            ):
                raise ValueError("Only zero-hit paths have null per-hit cost")
            actual = [x for x in actual if x is not None]
            expected = [y for y in expected if y is not None]
        saved, ref = np.asarray(actual), np.asarray(expected)
        if saved.shape != ref.shape:
            raise ValueError(f"Incorrect summary shape for {key}")
        if ref.dtype.kind == "f":
            if saved.dtype.kind not in "iuf" or not np.isfinite(saved).all():
                raise ValueError(f"Invalid measurement for {key}")
            np.testing.assert_allclose(
                saved, ref, atol=1e-10, rtol=0, equal_nan=False, err_msg=key
            )
        else:
            if saved.dtype.kind != ref.dtype.kind:
                raise ValueError(f"Incorrect summary type for {key}")
            np.testing.assert_array_equal(saved, ref, err_msg=key)
    return {"reproduced": True, **rebuilt}
