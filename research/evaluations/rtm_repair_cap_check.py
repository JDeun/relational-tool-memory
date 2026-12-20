"""Independent state transition audit for capped orientation beliefs."""

import numpy as np


def transition(forecast, weight, hazard, bound):
    """Return transition rows indexed by actual direction, purchase and belief."""
    p, joint = np.asarray(forecast), np.asarray(weight)
    if (
        p.ndim != 1
        or not p.size
        or joint.shape != (p.size, 2, 2)
        or any(
            x.dtype.kind not in "fiu" or not ((x >= 0) & (x <= 1)).all()
            for x in (p, joint)
        )
        or abs(joint.sum(dtype=np.float64) - 1) > 1e-12
        or any(
            not isinstance(x, (int, float, np.integer, np.floating))
            or not 0 <= x <= 0.5
            for x in (hazard, bound)
        )
    ):
        raise ValueError("Invalid forecast, joint probabilities or dynamics")
    p, joint = p.astype(float), joint.astype(float)
    hazard, bound = float(hazard), float(bound)
    # Flatten all report-one events, followed by report-zero events.
    one = joint[:, 1, 0] + joint[:, 0, 1]
    zero = joint[:, 0, 0] + joint[:, 1, 1]
    weights = (np.r_[one, zero], np.r_[zero, one])
    likelihood = np.r_[0.1 + 0.8 * p, 0.9 - 0.8 * p]

    def project(belief, mass):
        x = 128 * np.clip(hazard + (1 - 2 * hazard) * belief, bound, 1 - bound)
        lo = x.astype(np.intp)
        hi = np.minimum(lo + 1, 128)
        frac = x - lo
        return np.bincount(lo, mass * (1 - frac), minlength=129) + np.bincount(
            hi, mass * frac, minlength=129
        )

    result = np.empty((2, 2, 129, 129))
    for k in range(129):
        result[:, 0, k] = project(np.array([k / 128]), 1.0)
        normal = k * likelihood
        posterior = normal / (normal + (128 - k) * (1 - likelihood))
        for direction, mass in enumerate(weights):
            result[direction, 1, k] = project(posterior, mass)
    return result
