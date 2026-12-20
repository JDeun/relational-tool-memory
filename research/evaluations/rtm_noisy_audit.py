"""R5909 independent conditional-moment audit of checker noise and purchase costs."""

import numpy as np

_ERRORS = np.array([0.0, 0.10, 0.20, 0.25, 0.40, 0.50])
_Q = 0.25
_FEE = 0.04
_FORECAST = (3, 2, 2, 2, 48)
_POLICIES = (6, 9, 6)
_LOSS = (2, 6, 3, 2, 2, 12)


def _history():
    """P(previous error count, current rate) with shared or independent rates."""
    # Extend each count distribution by one Bernoulli draw at a time.
    counts = np.ones((1, len(_ERRORS)))
    for _ in range(8):
        updated = np.zeros((len(counts) + 1, len(_ERRORS)))
        updated[:-1] += counts * (1 - _ERRORS)
        updated[1:] += counts * _ERRORS
        counts = updated
    shared = counts / len(_ERRORS)
    independent = np.broadcast_to(shared.mean(axis=1, keepdims=True), shared.shape)
    return np.stack((shared, independent))


def _expected(prob, mask, rate, truth):
    # For binary report R the conditional mean of F is affine in R.
    w = _Q + (1 - 2 * _Q) * rate
    covariance = _Q * (1 - _Q) * (1 - 2 * rate)
    slope = covariance / (w * (1 - w))
    change = 1 - 2 * prob
    before = prob + change * _Q
    extended = rate.shape + (1,) * prob.ndim
    variance = (slope**2 * _ERRORS * (1 - _ERRORS)).reshape(extended) * change**2
    conditional = np.zeros(mask.shape, dtype=np.float64)
    for flip, weight in enumerate((1 - _Q, _Q)):
        y = truth[:, None, None, :, flip, :]
        report_mean = 1 - _ERRORS if flip else _ERRORS
        shift = (slope * (report_mean - w)).reshape(extended)
        after_mean = before + change * shift
        checked = (after_mean - y) ** 2 + variance + _FEE
        conditional += weight * np.where(mask, checked, (before - y) ** 2)
    by_item = np.einsum("shc,phc...->sp...", _history(), conditional)
    return by_item.reshape(*by_item.shape[:-1], 12, 4).mean(axis=(-3, -1))


def verify(prob, mask, rate, loss, truth):
    """Verify frozen policies against both history laws and return maximum error."""
    prob, mask, rate, loss, truth = map(np.asarray, (prob, mask, rate, loss, truth))
    if (
        prob.shape != _FORECAST
        or prob.dtype.kind != "f"
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or (prob > 1).any()
    ):
        raise ValueError("Invalid meaning probabilities")
    if (
        mask.shape != _POLICIES + _FORECAST
        or mask.dtype != bool
        or (mask.sum(axis=-1) > 12).any()
    ):
        raise ValueError("Invalid inspection mask or exceeded budget")
    if (
        rate.shape != _POLICIES
        or rate.dtype.kind != "f"
        or not np.isfinite(rate).all()
        or (rate < 0).any()
        or (rate > 0.5).any()
    ):
        raise ValueError("Invalid assumed reporting error")
    if truth.shape != (3, 2, 2, 48) or not np.isin(truth, (0, 1)).all():
        raise ValueError("Expected binary outcomes by orientation and flip")
    if loss.shape != _LOSS or loss.dtype.kind != "f" or not np.isfinite(loss).all():
        raise ValueError("Invalid tool costs")
    expected = _expected(
        prob.astype(float), mask, rate.astype(float), truth.astype(float)
    )
    error = float(np.max(np.abs(loss - expected)))
    if not np.isfinite(error) or error > 1e-12:
        raise ValueError(f"Conditional cost replay differs by {error:.17g}")
    return error
