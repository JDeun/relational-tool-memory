"""R5738. Center each pre-check forecast around recently completed runs."""

import numpy as np

WINDOW = 32


def _history(start, duration, ids, pr):
    if (
        start.ndim != 1
        or not len(start)
        or any(
            x.shape != start.shape or x.dtype.kind not in "iu"
            for x in (start, duration, ids)
        )
        or (duration <= 0).any()
        or max(int(start.max()), int(duration.max())) > np.iinfo(np.int64).max
        or len(np.unique(ids)) != len(start)
        or pr.shape != start.shape
        or pr.dtype.kind != "b"
    ):
        raise ValueError(
            "Expected integer run times, unique IDs and boolean event types"
        )
    start = start.astype(np.int64, copy=False)
    duration = duration.astype(np.int64, copy=False)
    if (start > np.iinfo(np.int64).max - duration).any():
        raise ValueError("Run end time overflow")
    finish = start + duration
    by_end = np.lexsort((ids, finish))
    stop = np.searchsorted(finish[by_end], start, side="left")
    position = stop[:, None] - 1 - np.arange(WINDOW)
    history = np.where(position >= 0, by_end[position.clip(min=0)], -1)

    # A type change restarts the reporting counter, not the predictor. Count
    # all eligible completions originating in this consecutive event segment,
    # even when older jobs displace some of them from the global window.
    by_start = np.lexsort((ids, start))
    changes = np.flatnonzero(np.diff(pr[by_start])) + 1
    early = np.empty(len(start), dtype=bool)
    for segment in np.split(by_start, changes):
        completed = np.searchsorted(
            np.sort(finish[segment]), start[segment], side="left"
        )
        early[segment] = completed < WINDOW
    return history, early


def _probs(values, shape):
    p = np.asarray(values, dtype=np.float64)
    if (
        p.shape != shape
        or not ((p > 0) & (p <= 1)).all()
        or not np.allclose(p.sum(axis=-1), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Expected aligned strictly positive probability triples")
    return p


def predict(v, prior):
    """Return the recent baseline and each method's quarter-strength adjustment.

    History indexes refer to the input rows, newest first, with -1 for absent
    records. Labels and prior predictions enter only after strict completion.
    """
    start, duration, ids, pr, y = (
        np.asarray(v[k]) for k in ("start", "duration", "ids", "pr", "y")
    )
    history, early = _history(start, duration, ids, pr)
    n = len(start)
    if y.shape != (n,) or y.dtype.kind not in "iu" or not np.isin(y, (0, 1, 2)).all():
        raise ValueError("Expected a class ID for each row")
    prior = _probs(prior, (3,))
    logits = np.log(_probs(v["probs"], (n, 2, 3, 16, 3)))
    logits -= logits.mean(axis=-1, keepdims=True)
    baseline = np.empty((n, 3))
    residual = np.zeros_like(logits)
    for i, indexes in enumerate(history):
        rows = indexes[indexes >= 0]
        counts = np.bincount(y[rows].astype(np.int64), minlength=3)
        baseline[i] = (counts + 4 * prior) / (len(rows) + 4)
        if len(rows) >= 4:
            residual[i] = logits[i] - logits[rows].mean(axis=0)
    scores = np.log(baseline)[:, None, None, None, :] + 0.25 * residual
    adjusted = np.exp(scores - scores.max(axis=-1, keepdims=True))
    adjusted /= adjusted.sum(axis=-1, keepdims=True)
    return {
        "baseline": baseline,
        "adjusted": adjusted,
        "history": history,
        "early": early,
        "residual": residual,
    }
