"""R5654. Match a history to each count of 256 checks, then estimate strength."""

from numbers import Integral

import numpy as np

FIELDS = ("A", "B", "se", "lambda")
ROWS = 2673
CHECKS = 256
HISTORIES = 128


def pair(hist, law, actual, j, a, b, r):
    """Draw X conditional on an archived count. Only (row, count) is returned."""
    hist = np.asarray(hist)
    law = np.asarray(law, float)
    actual = np.asarray(actual, float)
    if (
        any(not isinstance(v, Integral) or isinstance(v, bool) for v in (j, a, b, r))
        or j not in range(3)
        or a not in range(4)
        or b not in range(4)
        or r not in range(64)
        or hist.shape != (CHECKS + 1,)
        or hist.dtype.kind not in "iu"
        or not ((hist >= 0) & (hist <= HISTORIES)).all()
        or hist.sum() != HISTORIES
        or law.shape != (ROWS, 3, 2)
        or not (law >= 0).all()
        or not abs(law.sum() - 1) < 1e-12
        or actual.shape != (2,)
        or not ((0 <= actual) & (actual <= 1)).all()
    ):
        raise ValueError(
            "Invalid histogram, class law, confirmation rates or draw index"
        )
    rng = np.random.default_rng(np.random.SeedSequence([5654, j, a, b, r]))
    bits = np.repeat(np.arange(CHECKS + 1), hist.astype(np.int64))
    rows = law.sum(1)
    mass = rows.sum(0)
    # The binomial coefficient cancels between classes. Handle zero prior
    # mass and deterministic replies without evaluating zero times log(0).
    log_joint = np.full((2, HISTORIES), -np.inf)
    for y, rate in enumerate(actual):
        if mass[y] == 0:
            continue
        if rate in (0, 1):
            log_joint[y, bits == CHECKS * rate] = np.log(mass[y])
        else:
            log_joint[y] = (
                np.log(mass[y])
                + bits * np.log(rate)
                + (CHECKS - bits) * np.log1p(-rate)
            )
    norm = np.logaddexp(*log_joint)
    if not np.isfinite(norm).all():
        raise ValueError("A confirmation count has no support under either class")
    with np.errstate(under="ignore"):
        prob = np.exp(log_joint[1] - norm)
    high = rng.random(HISTORIES) < prob
    index = np.empty(HISTORIES, dtype=np.int64)
    for y in (0, 1):
        take = high == y
        if take.any():
            index[take] = rng.choice(ROWS, size=int(take.sum()), p=rows[:, y] / mass[y])
    return np.column_stack((index, bits)).astype(np.int64, copy=False)


def strength(pairs, recent, candidates, params):
    """Fit one movement coefficient per draw and candidate using only observed pairs."""
    pairs = np.asarray(pairs)
    recent, candidates, params = (
        np.asarray(v, float) for v in (recent, candidates, params)
    )
    if (
        pairs.ndim != 3
        or pairs.shape[1:] != (HISTORIES, 2)
        or pairs.dtype.kind not in "iu"
        or not ((pairs >= 0) & (pairs <= [ROWS - 1, CHECKS])).all()
        or recent.shape != (ROWS,)
        or candidates.ndim != 2
        or candidates.shape[1:] != recent.shape
        or not len(candidates)
        or params.shape != (len(pairs), 3)
        or any(not ((0 <= x) & (x <= 1)).all() for x in (recent, candidates, params))
        or not ((params[:, 0] > 0) & (params[:, 0] < 1)).all()
        or not (params[:, 2] > params[:, 1]).all()
    ):
        raise ValueError("Invalid matched observations, forecasts or fitted parameters")
    rows = pairs[:, :, 0]
    prevalence, low, high = params.T[:, :, None, None]

    def adjust(p):
        positive = prevalence * p
        return positive / (positive + (1 - prevalence) * (1 - p))

    base = adjust(recent[rows][:, None, :])
    d = adjust(candidates[:, rows].transpose(1, 0, 2)) - base
    label = (pairs[:, None, :, 1] / CHECKS - low) / (high - low)
    # The 256 bits form a single noisy label for one sampled class per history.
    h = d * (label - base)
    a = (d**2).mean(-1)
    b = h.mean(-1)
    se = h.std(axis=-1, ddof=1) / np.sqrt(HISTORIES)
    value = np.divide(b - 1.645 * se, a, out=np.zeros_like(a), where=a > 0)
    result = np.stack((a, b, se, np.clip(value, 0, 1)), axis=-1)
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite strength estimates")
    return result
