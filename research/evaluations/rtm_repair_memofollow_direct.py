"""Predict signed eight-state profiles using embeddings and training labels only."""

import numpy as np

NAMES = (
    "centerNearest",
    "centerTop5",
    "centerRidge01",
    "centerRidge1",
    "centerRbf1",
    "centerRbf4",
    "centerRbf16",
    "rawNearest",
    "rawTop5",
    "rawRidge01",
    "rawRbf4",
)
_TOL = 1e-12


def _canonical(bits, train):
    for name, x, shape in (("bits", bits, (256, 8, 5)), ("train", train, (128, 8))):
        if x.shape != shape or x.dtype.kind not in "iu" or not np.isin(x, (0, 1)).all():
            raise ValueError(f"Expected binary integer {name} of shape {shape}")
    old, new, partner_old, partner_new, amount = np.moveaxis(
        bits.astype(np.int64), 2, 0
    )
    state = 4 * amount + 2 * (old ^ new) + (partner_old ^ partner_new)
    if not (np.sort(state, axis=1) == np.arange(8)).all():
        raise ValueError("Every condition must contain each canonical state once")
    profile = np.empty((128, 8), np.float64)
    np.put_along_axis(profile, state[:128], 2 * train.astype(np.float64) - 1, axis=1)
    return profile, state[128:]


def _unit(x):
    # Scale first to avoid overflow with large finite coordinates. A zero
    # vector has zero similarity with every other row.
    scale = np.abs(x).max(axis=1, keepdims=True)
    scaled = x / np.where(scale > 0, scale, 1)
    norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    return scaled / np.where(norm > 0, norm, 1)


def _nearest(sim, profile, k):
    # Split any remaining votes evenly over ties at the cutoff. Picking the
    # first k row indices would make this control depend on training order.
    cutoff = np.partition(sim, -k, axis=1)[:, -k, None]
    above = sim > cutoff + _TOL
    tied = np.abs(sim - cutoff) <= _TOL
    share = (k - above.sum(axis=1, keepdims=True)) / tied.sum(axis=1, keepdims=True)
    return (above + tied * share) @ profile / k


def _predict(vectors, profile, centered):
    # Only training columns appear in either the solve or its prediction.
    gram = vectors @ vectors[:128].T
    sim = gram[128:]
    predictions = [_nearest(sim, profile, k) for k in (1, 5)]

    def ridge(kernel, penalty):
        weights = np.linalg.solve(kernel[:128] + penalty * np.eye(128), profile)
        return kernel[128:] @ weights

    predictions.append(ridge(gram, 0.1))
    if centered:
        predictions.append(ridge(gram, 1.0))
    square = np.einsum("ij,ij->i", vectors, vectors)
    # Half squared distance is 1 - cosine for two nonzero unit vectors.
    distance = np.maximum((square[:, None] + square[None, :128]) / 2 - gram, 0)
    for gamma in (1, 4, 16) if centered else (4,):
        predictions.append(ridge(np.exp(-gamma * distance), 0.1))
    return predictions


def direct(emb, bits, train):
    """Return float64 margins in each held-out condition's original state order."""
    emb, bits, train = map(np.asarray, (emb, bits, train))
    if (
        emb.ndim != 2
        or emb.shape[0] != 256
        or emb.shape[1] < 1
        or emb.dtype not in (np.float32, np.float64)
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Expected 256 finite float32 or float64 embeddings")
    profile, states = _canonical(bits, train)
    raw = _unit(emb.astype(np.float64, copy=False))
    centered = raw - raw[:128].mean(axis=0)
    centered[np.linalg.norm(centered, axis=1) <= _TOL] = 0
    columns = _predict(_unit(centered), profile, True) + _predict(raw, profile, False)
    margins = np.stack(columns, axis=-1)
    # Keep algebraic ties at zero despite floating point summation order.
    margins[np.abs(margins) <= _TOL] = 0
    return np.take_along_axis(margins, states[..., None], axis=1)
