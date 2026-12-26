"""Independent two-state forward check of delayed receipt audits."""

import numpy as np


def _risks():
    # Keep the likelihood numerators as Python integers (19**16 exceeds int64).
    table = []
    for k in range(17):
        high = 9**k * 11 ** (16 - k)
        low = 19 ** (16 - k)
        u = 0.05 + 0.4 * (high / (high + low))
        table.append((u, 0.5 - u))
    return np.array(table, dtype=np.float64)


def track(count, damaged, audit):
    """Return reversed-state probabilities under switching and fixed-window models."""
    shape = (2, 128, 64, 8)
    for name, x, expected, dtype in (
        ("count", count, shape, np.int64),
        ("damaged", damaged, shape, np.bool_),
        ("audit", audit, (128, 64), np.int64),
    ):
        if not isinstance(x, np.ndarray) or x.shape != expected or x.dtype != dtype:
            raise ValueError(f"invalid {name} shape or dtype")
    if np.any((count < 0) | (count > 16)):
        raise ValueError("invalid correction count")
    if np.any((audit < 0) | (audit >= 8)):
        raise ValueError("invalid audit slot")

    # At most the first 62 audited outcomes can arrive before the horizon.
    idx = (slice(None), np.arange(128)[:, None], np.arange(62), audit[:, :62])
    risk = _risks()[count[idx]]
    emission = np.where(damaged[idx][..., None], risk, 1 - risk)
    prior = np.array([0.98, 0.02])
    transition = np.array([[0.96, 0.04], [0.04, 0.96]])
    posterior = np.empty(shape[:-1], dtype=np.float64)
    posterior[..., :2] = (prior[1], (prior @ transition)[1])
    window = np.full_like(posterior, prior[1])

    forward = prior
    for j in range(62):
        # Filter at the audited time j. Keep the one-step prediction for
        # the next filter update, but report the two-step prediction at j+2.
        weighted = forward * emission[..., j, :]
        filtered = weighted / weighted.sum(axis=-1, keepdims=True)
        forward = filtered @ transition
        posterior[..., j + 2] = (forward @ transition)[..., 1]

        recent = emission[..., max(0, j - 7) : j + 1, :]
        fixed = prior * recent.prod(axis=-2)
        window[..., j + 2] = fixed[..., 1] / fixed.sum(axis=-1)
    return posterior, window
