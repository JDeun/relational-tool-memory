"""R5669. Select one check using a joint posterior over link and policy errors."""

import numpy as np
from rtm_carry_online_budget_confirmation_source_binding_policy import AUDIT_COST, FLIP


def _variance(p):
    return p * (1 - p)


def choose(u, posterior, price):
    """Cross each historical posterior with each pair of static forecasts.

    Posterior columns correspond to (bad link, policy flip) = 00, 01, 10, 11.
    The table contains prior, audit good, audit bad, signal 0 and signal 1.
    The signal is the raw sentinel bit XOR C0. Ties prefer skip, then audit.
    """
    u, posterior, price = map(np.asarray, (u, posterior, price))
    if (
        u.ndim != 2
        or not len(u)
        or u.shape[1] != 2
        or u.dtype.kind not in "iuf"
        or not ((0 <= u) & (u <= 1)).all()
        or posterior.ndim != 2
        or not len(posterior)
        or posterior.shape[1] != 4
        or posterior.dtype.kind != "f"
        or not ((0 < posterior) & (posterior < 1)).all()
        or not (abs(posterior.sum(1, dtype=np.float64) - 1) < 1e-12).all()
        or price.ndim != 0
        or price.dtype.kind not in "iuf"
        or not 0 <= price <= 1
    ):
        raise ValueError(
            "Expected static forecasts, positive joint probabilities and a scalar price"
        )
    u = u.astype(np.float64, copy=False)
    w = posterior.astype(np.float64, copy=False)

    # Condition drift on the revealed link status, retaining b,d dependence.
    good_mass = w[:, 0:1] + w[:, 1:2]
    bad_mass = w[:, 2:3] + w[:, 3:4]
    drift_good = w[:, 1:2] / good_mass
    drift_bad = w[:, 3:4] / bad_mass
    good = (1 - drift_good) * u[:, 0] + drift_good * (1 - u[:, 0])
    bad = (1 - drift_bad) * u[:, 1] + drift_bad * (1 - u[:, 1])
    total = good_mass + bad_mass
    prior = (good_mass * good + bad_mass * bad) / total
    audit = (
        AUDIT_COST + (good_mass * _variance(good) + bad_mass * _variance(bad)) / total
    )

    yes0, yes1 = prior * FLIP, prior * (1 - FLIP)
    mass0 = yes0 + (1 - prior) * (1 - FLIP)
    mass1 = yes1 + (1 - prior) * FLIP
    signal0, signal1 = yes0 / mass0, yes1 / mass1
    sentinel = float(price) + (mass0 * _variance(signal0) + mass1 * _variance(signal1))
    table = np.stack((prior, good, bad, signal0, signal1), axis=-1)
    risks = np.stack((_variance(prior), audit, sentinel), axis=-1)
    return table, risks, np.argmin(risks, axis=-1)
