"""Direct conditional estimates of dictionary payback from training receipts.

The three raw savings are old 128, current 32 and current 192 bytes. Round
each to the nearest bin of width 4, 2 and 6 respectively, with ties to even.
Each cell holds counts of distinct 512-byte savings y observed in training.
At query repetition count k, successes are exactly the counts with k*y > 1024.

The global Beta(1,1) predictive mean is (s+1)/(n+2). Each narrower cell
uses (s+8*p)/(n+8) with its broader cell's estimate p as an empirical prior.
A missing cell inherits p. The parent includes the child records, so this
is a shrinkage rule and its pseudo-counts are not independent measurements.

Full proceeds from global to 192, (32,192), then (128,32,192).
Recent stops at (32,192). History goes from global to 32 and (128,32).
"""

from collections import Counter, defaultdict

import numpy as np

_WIDTH = (4, 2, 6)
_PATHS = {
    "full": ((2,), (1, 2), (0, 1, 2)),
    "recent": ((2,), (1, 2)),
    "history": ((1,), (0, 1)),
}


def _bins(x, columns):
    values = np.asarray(x)
    if values.ndim != 2 or values.shape[1] != 3 or values.dtype.kind not in "iuf":
        raise ValueError("Expected numeric savings of shape (n, 3)")
    bins = {}
    for j in columns:
        col = values[:, j].astype(np.float64)
        if not np.isfinite(col).all():
            raise ValueError("Selected savings must be finite")
        bins[j] = np.rint(col / _WIDTH[j]).tolist()
    return bins, len(values)


def _vector(a, n):
    a = np.asarray(a)
    if a.shape != (n,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Expected a finite numeric value per row")
    return a.astype(np.float64)


def fit(x, y):
    """Build counted training distributions for all three control paths."""
    bins, n = _bins(x, (0, 1, 2))
    labels = _vector(y, n)
    if not n:
        raise ValueError("Training requires at least one record")
    state = {}
    for cols in ((), *_PATHS["full"], *_PATHS["history"]):
        cells = defaultdict(Counter)
        for i, label in enumerate(labels):
            cells[tuple(bins[j][i] for j in cols)][label] += 1
        state[cols] = {}
        for key, freq in cells.items():
            support = np.array(sorted(freq))
            counts = np.array([freq[v] for v in support], dtype=np.int64)
            # Tail at index len(support) is zero, including all break-even ties.
            tail = np.append(counts[::-1].cumsum()[::-1], 0)
            state[cols][key] = (support, tail)
    return state


def predict(x, k, state, mode="full"):
    """Return a probability per query using only columns available in mode."""
    if mode not in _PATHS:
        raise ValueError("Expected full, recent or history")
    path = _PATHS[mode]
    bins, n = _bins(x, path[-1])
    repeats = _vector(k, n)
    if np.any((repeats < 1) | (repeats != np.floor(repeats))):
        raise ValueError("Repetition counts must be positive integers")
    support, tail = state[()][()]
    p = (tail[np.searchsorted(support, 1024 / repeats, side="right")] + 1) / (
        tail[0] + 2
    )
    for cols in path:
        cells = state[cols]
        for i, copies in enumerate(repeats):
            cell = cells.get(tuple(bins[j][i] for j in cols))
            if cell is not None:
                support, tail = cell
                wins = tail[support.searchsorted(1024 / copies, side="right")]
                p[i] = (wins + 8 * p[i]) / (tail[0] + 8)
    return p
