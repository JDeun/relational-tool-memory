"""Match a query to one of two service records using public cosine similarities."""

import numpy as np

NAMES = (
    "embedding",
    "third",
    "twoThirds",
    "finalMean",
    "finalLast",
    "character",
    "trainBest",
    "scaledMean",
    "ridge",
)
BEST = NAMES.index("ridge")


def _fit(delta, quantities, target):
    """Fit only on ambiguous northern rows. Positive margins favor record zero."""
    if not len(delta) or not np.isin(target, (6, 7)).all():
        raise ValueError("Expected ambiguous training examples with quantity 6 or 7")
    sign = np.where(target == quantities[:, 0], 1.0, -1.0)
    # In an exact tie the smaller quantity wins, regardless of record order.
    hits = np.where(delta == 0, target[:, None] == 6, delta * sign[:, None] > 0)
    single = hits.sum(axis=0).argmax()
    rms = np.sqrt(np.mean(delta**2, axis=0))
    scale = np.divide(1.0, rms, where=rms > 1e-12, out=np.zeros_like(rms))
    x = delta * scale
    # Unit L2 penalty on the sum of squared errors. Swapping any pair
    # negates its feature vector and target, leaving both normal equations intact.
    coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ sign)
    return single, scale, coef


def predict(sim, keys, train):
    """Return held-out lane and amount per comparator, with no held-out labels."""
    sim, keys, train = map(np.asarray, (sim, keys, train))
    if (
        sim.ndim != 3
        or sim.shape[1:] != (2, 6)
        or sim.dtype.kind not in "fiu"
        or not np.isfinite(sim).all()
        or (np.abs(sim) > 1.00001).any()
    ):
        raise ValueError(
            "Expected finite cosine similarities for two records and six channels"
        )
    n = len(sim)
    if (
        keys.shape != (n, 8)
        or keys.dtype.kind not in "biu"
        or not np.isin(keys, (0, 1)).all()
    ):
        raise ValueError("Expected eight binary public inputs per row")
    if (
        train.ndim != 2
        or train.shape[1] != 2
        or not 0 < len(train) < n
        or train.dtype.kind not in "iu"
        or not np.isin(train[:, 0], (0, 1)).all()
        or not np.isin(train[:, 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Expected northern lane and amount labels only")
    cut = len(train)
    keys = keys.astype(np.int64, copy=False)
    past, current, probe, preferred = keys[:, :4].T
    reversal = keys[:, 4::2] ^ keys[:, 5::2]
    if (reversal[:, 0] == reversal[:, 1]).any():
        raise ValueError("Service audits must imply opposite history directions")
    quantities = 6 + (past[:, None] ^ reversal)
    delta = sim[:, 0].astype(float) - sim[:, 1].astype(float)
    ambiguous = (current & probe).astype(bool)
    rows = np.flatnonzero(ambiguous[:cut])
    single, scale, coef = _fit(delta[rows], quantities[rows], train[rows, 1])

    diff = delta[cut:]
    x = diff * scale
    margins = np.column_stack((diff, diff[:, single], x.mean(1), x @ coef))
    q0, q1 = quantities[cut:].T
    choice = np.where(margins > 0, q0[:, None], np.where(margins < 0, q1[:, None], 6))
    out = np.empty((len(diff), len(NAMES), 2), dtype=np.int64)
    out[..., 0] = (preferred ^ (current & (1 - probe)))[cut:, None]
    out[..., 1] = np.where(ambiguous[cut:, None], choice, 8)
    return out
