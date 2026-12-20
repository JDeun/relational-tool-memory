"""R5915. Predict retrieval correctness per display from pre-write signals."""

import numpy as np


def _features(t, c, rms):
    # With no cosine signal in training, its columns have zero ridge weights.
    z = c / rms if rms > 0 else np.zeros_like(c)
    return np.column_stack((np.ones_like(t), abs(t), abs(z), t * z, abs(t) * abs(z)))


def gate(t, c, pairs, fold):
    """Use 15 development tools per held-out tool and all 16 for transfer.

    Each pair lists the display with correct A first and correct B second.
    Coefficients act on features with the corresponding fold's cosine RMS.
    """
    t, c, pairs, fold = map(np.asarray, (t, c, pairs, fold))
    if any(x.shape != (224,) or x.dtype.kind not in "fiu" for x in (t, c)):
        raise ValueError("Expected one real retrieval signal and cosine per display")
    t, c = t.astype(float), c.astype(float)
    if not (np.abs(t) <= 1).all() or not (np.abs(c) <= 1 + 1e-12).all():
        raise ValueError("Invalid tanh or cosine")
    if (
        pairs.shape != (64, 2)
        or pairs.dtype.kind not in "iu"
        or fold.shape != (224,)
        or fold.dtype.kind not in "iu"
        or (fold < 0).any()
        or (fold > 16).any()
        or not np.array_equal(np.sort(pairs.ravel()), np.flatnonzero(fold < 16))
        or not np.array_equal(fold[pairs[:, 0]], fold[pairs[:, 1]])
        or not np.array_equal(np.sort(fold[pairs[:, 0]]), np.repeat(np.arange(16), 4))
    ):
        raise ValueError("Expected four complete development pairs per tool")

    # No target is assigned to any of the 96 transfer displays.
    y = np.sign(t[pairs]) * np.array([1.0, -1.0])
    rms = np.empty(17)
    coef = np.empty((17, 5))
    score = np.empty(224)
    for i in range(17):
        train = fold[pairs[:, 0]] != i
        rows = pairs[train].ravel()
        rms[i] = np.sqrt(np.mean(c[rows] ** 2))
        x = _features(t[rows], c[rows], rms[i])
        coef[i] = np.linalg.solve(x.T @ x + np.eye(5), x.T @ y[train].ravel())
        out = fold == i
        score[out] = _features(t[out], c[out], rms[i]) @ coef[i]
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite trust prediction")
    take = (score > 0) & (t != 0)
    return {"take": take, "score": score, "coef": coef, "rms": rms}
