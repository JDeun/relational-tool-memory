"""R5638. Fit trust strengths from a fixed budget of selectively logged replies."""

import numpy as np

DESIGNS = ("highIPW", "highNaive", "lowIPW", "lowNaive", "uniform")
FIELDS = ("Ahat", "Bhat", "lambda")


def _counts(values):
    values = np.asarray(values)
    if values.dtype.kind not in "iuf" or not (values >= 0).all():
        raise ValueError("Expected nonnegative counts")
    if values.dtype.kind == "f" and (
        not np.isfinite(values).all() or not (values == np.floor(values)).all()
    ):
        raise ValueError("Expected finite integer counts")
    return values.astype(np.float64, copy=False)


def estimate(counts, selected, p, fitted):
    """Return [..., design, arm, field] using all histories for Ahat.

    counts has trailing axes (low/high deviation, row). selected adds a
    leading design axis (high tilt, low tilt, uniform) and trailing bit axis.
    Each design spends K probes on the same 4K histories. Only the numerator
    depends on inclusion probabilities, with the uniform design as reference.
    """
    counts, selected = _counts(counts), _counts(selected)
    p, fitted = np.asarray(p, dtype=np.float64), np.asarray(fitted, dtype=np.float64)
    if (
        p.ndim != 2
        or not all(p.shape)
        or fitted.shape != (2,)
        or not all(((v >= 0) & (v <= 1)).all() for v in (p, fitted))
        or counts.shape[-2:] != (2, p.shape[1])
        or selected.shape != (*counts.shape[:-2], 3, 2, p.shape[1], 2)
    ):
        raise ValueError("Expected aligned strata, selected bits, arms and rates")
    sizes = counts.sum(-1)
    k = sizes[..., 0] / 2
    used = selected.sum(-1)
    quotas = used.sum(-1)
    if (
        not (np.isfinite(k) & (k > 0)).all()
        or not (sizes[..., 0] == sizes[..., 1]).all()
        or not (used <= counts[..., None, :, :]).all()
        or not (
            quotas[..., :2, :] == k[..., None, None] * np.array([[1, 3], [3, 1]]) / 4
        ).all()
        or not (quotas[..., 2, :].sum(-1) == k).all()
    ):
        raise ValueError("Expected two equal strata and three valid K-probe samples")

    delta = p - 0.5
    a = (counts.sum(-2) @ (delta**2).T) / (4 * k[..., None])
    b = np.zeros((*k.shape, len(DESIGNS), len(p)))
    strength = np.zeros_like(b)
    gap = fitted[1] - fitted[0]
    if gap != 0:
        centered = selected[..., 1] - used * fitted.mean()
        totals = (centered.reshape(-1, p.shape[1]) @ delta.T).reshape(
            *k.shape, 3, 2, len(p)
        )
        low, high = totals[..., 0, :], totals[..., 1, :]
        # Inverse inclusion weights 8 and 8/3 divided by 4K.
        b[..., 0, :] = 2 * (low[..., 0, :] + high[..., 0, :] / 3)
        b[..., 1, :] = low[..., 0, :] + high[..., 0, :]
        b[..., 2, :] = 2 * (low[..., 1, :] / 3 + high[..., 1, :])
        b[..., 3, :] = low[..., 1, :] + high[..., 1, :]
        b[..., 4, :] = low[..., 2, :] + high[..., 2, :]
        b /= k[..., None, None]
        b /= gap
        if gap > 0:
            np.divide(b, a[..., None, :], out=strength, where=a[..., None, :] > 0)
            np.clip(strength, 0, 1, out=strength)
    return np.stack((np.broadcast_to(a[..., None, :], b.shape), b, strength), axis=-1)
