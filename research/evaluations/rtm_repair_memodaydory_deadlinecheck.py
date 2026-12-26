"""Recount completed hits at every event deadline using integer arithmetic."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np


def _integers(x, shape, name):
    if not isinstance(x, np.ndarray) or x.dtype != np.int64 or x.shape != shape:
        raise ValueError(f"Expected an int64 array of shape {shape} for {name}")
    return x


def check_grid(raw):
    """Verify profile ordering and all ordered pairs in the three-batch grid."""
    if not isinstance(raw, Mapping) or set(raw) != {"ticks", "hits", "gap"}:
        raise ValueError("Expected only ticks, hits and gap")
    ticks = _integers(raw["ticks"], (729, 3), "ticks")
    hits = _integers(raw["hits"], (729, 3), "hits")
    gap = _integers(raw["gap"], (2, 729, 729), "gap")
    digits = np.arange(729, dtype=np.int64)[:, None] // [81, 9, 1] % 9
    if not np.array_equal(ticks, 19 + digits // 3) or not np.array_equal(
        hits, digits % 3
    ):
        raise ValueError("Unexpected profile or profile order")

    histograms = []
    for s, scale in enumerate((20, 21)):
        worst = np.zeros((729, 729), dtype=np.int64)
        # The reference can gain hits only at 19, 20 and 21. Count every
        # simultaneously completed batch before comparing the two profiles.
        for deadline in (19, 20, 21):
            reference = np.sum(hits, axis=1, where=ticks <= deadline)
            candidate = np.sum(hits, axis=1, where=20 * ticks <= scale * deadline)
            shortfall = reference[None, :] - candidate[:, None]
            np.maximum(worst, shortfall, out=worst)
        if not np.array_equal(worst, gap[s]):
            raise ValueError(f"Incorrect deadline gap at scale {scale}/20")
        histograms.append(np.bincount(worst.ravel(), minlength=7).tolist())
    return {"reproduced": True, "histograms": histograms}


def _index(x):
    return isinstance(x, Integral) and not isinstance(x, (bool, np.bool_))


def _same(value, expected):
    if isinstance(expected, dict):
        return (
            isinstance(value, dict)
            and value.keys() == expected.keys()
            and all(_same(value[key], v) for key, v in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(value, list)
            and len(value) == len(expected)
            and all(_same(x, y) for x, y in zip(value, expected, strict=True))
        )
    if expected is None:
        return value is None
    return _index(value) and int(value) == expected


def _comparison(eligible, candidate, counts):
    rows = {i: [i, 0, 0, 0, 0] for i in eligible}
    deficit = [[0, 0], [0, 0]] if eligible else None
    if eligible:
        for complete in counts:
            now = complete[candidate][0]
            best_now = max(complete[i][0] for i in eligible)
            for s in (0, 1):
                later = complete[candidate][s]
                best_later = max(complete[i][s] for i in eligible)
                deficit[s][0] = max(deficit[s][0], best_now - later)
                deficit[s][1] = max(deficit[s][1], now - best_later)
                a = 1 + 2 * s
                for i, row in rows.items():
                    row[a] = max(row[a], complete[i][0] - later)
                    row[a + 1] = max(row[a + 1], now - complete[i][s])
    return {"eligible": eligible, "deficit": deficit, "single": list(rows.values())}


def check_panel(hits, ns, peak, extra, candidate, direct, report):
    """Verify bidirectional deficits against individual paths and their envelope."""
    if not isinstance(hits, np.ndarray) or hits.ndim != 2:
        raise ValueError("Expected a matrix of hits")
    n, m = hits.shape
    if n < 2 or m < 1:
        raise ValueError("At least two paths and one batch required")
    for value, name in ((hits, "hits"), (ns, "ns"), (peak, "peak"), (extra, "extra")):
        _integers(value, (n, m), name)
    if hits.min() < 0 or hits.max() > 8 or ns.min() < 1 or peak.min() < 1:
        raise ValueError("Invalid hits, elapsed time or peak memory")
    if extra.min() < 0 or (extra > peak).any():
        raise ValueError("Extra memory must lie between zero and the measured peak")
    try:
        indices = list(direct)
    except TypeError as exc:
        raise ValueError("Expected a collection of direct indices") from exc
    if not indices or isinstance(direct, (Mapping, set, frozenset, bytes, bytearray)):
        raise ValueError("Expected nonempty ordered direct indices")
    paths = [candidate, *indices]
    if not all(_index(i) and 0 <= int(i) < n for i in paths):
        raise ValueError("Invalid candidate or direct index")
    candidate, *indices = map(int, paths)
    if len(set(indices)) != len(indices) or candidate in indices:
        raise ValueError("Paths must be distinct")

    high = peak.max(axis=1).tolist()
    growth = extra.max(axis=1).tolist()
    cap, margin = high[candidate], growth[candidate]
    groups = {
        "open": indices,
        "peak": [i for i in indices if high[i] <= cap],
        "extra": [i for i in indices if growth[i] <= margin],
        "both": [i for i in indices if high[i] <= cap and growth[i] <= margin],
        "both105": [
            i
            for i in indices
            if high[i] * 20 <= cap * 21 and growth[i] * 20 <= margin * 21
        ],
    }

    # Convert counters to Python integers before scaling to avoid int64 overflow.
    rows = {
        i: list(zip(ns[i].tolist(), hits[i].tolist(), strict=True))
        for i in (candidate, *indices)
    }
    counts = []
    for deadline in sorted({t for row in rows.values() for t, _ in row}):
        counts.append(
            {
                i: (
                    sum(h for t, h in row if t <= deadline),
                    sum(h for t, h in row if 20 * t <= 21 * deadline),
                )
                for i, row in rows.items()
            }
        )
    expected = {
        name: _comparison(eligible, candidate, counts)
        for name, eligible in groups.items()
    }
    if not _same(report, expected):
        raise ValueError("Resource membership or deadline deficits differ")
    return True
