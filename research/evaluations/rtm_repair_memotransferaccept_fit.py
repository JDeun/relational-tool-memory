"""R7972. Fit the value of accepting a correct or incorrect replacement."""

import numpy as np
from rtm_repair_memoreviseorder_policy import RATES, law
from rtm_repair_memoseparatelearn_fit import _features, _weights
from rtm_repair_memoseparatelearn_policy import inputs
from rtm_repair_memotransfercheck_data import fit_allocators


def _targets(v, i, j):
    """Integrate the hidden truth conditional on the original audit and observations."""
    old, recent = RATES.T
    audits = law(12, old)[i] * law(12, recent)[j] / len(RATES)
    mass = np.zeros((len(i), 1, 1, 2, 2))
    change = np.zeros((2, 2, *v.shape))
    for truth, h, b in np.ndindex(2, 2, 2):
        response = (
            (old if h != truth else 1 - old)
            * (recent if b != truth else 1 - recent)
            / 2
        )
        weight = (audits @ response)[:, None, None]
        mass[..., h, b] += weight
        # The same pre-call record is used for both possible source outcomes.
        before = v[..., h, b]
        signed = (0.5 - truth) * weight
        for wrong, returned in enumerate((truth, 1 - truth)):
            change[0, wrong, ..., h, b] += signed * (v[..., returned, b] - before)
            change[1, wrong, ..., h, b] += signed * (v[..., h, returned] - before)
    return np.broadcast_to(mass, v.shape), change / mass


def fit(dev, z):
    """Return raw intercepts and slopes by reader, checked slot and replacement error."""
    margins, votes = inputs(dev, z)
    i, j = np.indices((13, 13)).reshape(2, -1)
    profile = np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))
    weights = np.empty((3, 2, 2, 14))
    for reader, (m, v) in enumerate(zip(margins, votes, strict=True)):
        x = _features(m[profile], i, j).reshape(-1, 13)
        mass, change = _targets(v[profile].astype(float), i, j)
        np.testing.assert_allclose(mass.sum(), 128, rtol=0, atol=1e-10)
        for slot, wrong in np.ndindex(2, 2):
            weights[reader, slot, wrong] = _weights(
                x, change[slot, wrong].ravel(), mass.ravel()
            )[0]
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite acceptance coefficients")
    # The baseline vote cancels when subtracting the two correct-source targets.
    # Ridge regression with the same weights and penalty is linear in those targets.
    np.testing.assert_allclose(
        weights[:, 0, 0] - weights[:, 1, 0],
        fit_allocators(dev, z)[:, 0],
        rtol=1e-10,
        atol=1e-10,
    )
    return weights
