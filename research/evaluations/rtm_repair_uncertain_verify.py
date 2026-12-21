"""R6895. Continuous lower certificates and history-sensitive decision ceilings."""

from fractions import Fraction
from itertools import pairwise
from math import comb

import numpy as np
import rtm_repair_uncertain_policy as src
from rtm_repair_losslimit_verify import changes

io, PINS, REG = src.io, src.PINS, src.REG
LOCK = "4c362d21a4d7129191803b1a8fc1495f7ae3201787b1df11ae739cc01d11acc2"
COMMIT = "dbe9d77d6e8533331baa4e11ffa4bafa7a8513fd"
DEST = src.file(6895, "verify")


def reliability(x):
    return Fraction(str(round(float(2 * x - 1), 8)))


def extract(flip):
    if flip.shape != (21, 4) or not ((flip >= 0) & (flip <= 1)).all():
        raise ValueError("Invalid signs or weights")
    mask = (np.arange(21)[:, None] - 10) * np.array([1, -1, -1, 1]) < 0
    w = flip.max(1)
    if (
        not np.array_equal(flip, mask * w[:, None])
        or not np.array_equal(w, w[::-1])
        or (np.diff(w[10:]) < 0).any()
    ):
        raise ValueError("Expected symmetric monotone evidence")
    return w


def coefficients(a, b0, b1, w):
    """Degree 21 Bernstein form on [b0,b1], using exact rational arithmetic."""
    u, v = (1 + a * b0) / 2, (1 + a * b1) / 2
    z = [Fraction(float(value)) for value in w]
    rows = []
    for j in range(21):
        pmf = [Fraction(1)]
        for p in [u] * (20 - j) + [v] * j:
            pmf = [
                (1 - p) * x + p * y for x, y in zip(pmf + [0], [0] + pmf, strict=True)
            ]
        den = sum(x * y for x, y in zip(z, pmf, strict=True))
        num = sum(
            x * y * ((k > 10) - (k < 10))
            for k, (x, y) in enumerate(zip(z, pmf, strict=True))
        )
        rows.append(((a * num - b0 * den) / 4, (a * num - b1 * den) / 4))
    return [
        ((21 - j) * (rows[j][0] if j < 21 else 0) + j * (rows[j - 1][1] if j else 0))
        / 21
        for j in range(22)
    ]


def lower_bound(coef, depth=0):
    lo = min(coef)
    if lo == min(coef[0], coef[-1]) or depth == 12:
        return lo
    left, right = [coef[0]], [coef[-1]]
    while len(coef) > 1:
        coef = [(x + y) / 2 for x, y in pairwise(coef)]
        left.append(coef[0])
        right.append(coef[-1])
    return min(lower_bound(left, depth + 1), lower_bound(right[::-1], depth + 1))


def old_counts(q):
    p = (1 + np.prod(2 * q - 1)) / 2
    f = np.array([comb(16, k) * p**k * (1 - p) ** (16 - k) for k in range(17)])
    return (f + f[::-1]) / 2


def ceiling(gq, cq, history):
    # The gain instrument and independent-case loss instrument can differ.
    plus, _, minus = changes(gq, 20)
    cost = -changes(cq, 20)[1]
    gain = (plus + minus) / 2
    if history:
        gain = old_counts(gq)[:, None, None, None] * gain
        cost = old_counts(cq)[:, None, None, None] * cost
    # The high-accuracy sign cannot improve by reversal in either instrument.
    if (gain[..., 2:] > gain[..., :2] + 1e-14).any() or (
        cost[..., 2:] < cost[..., :2] - 1e-14
    ).any():
        raise ValueError("Strong-sign dominance failed")
    price = cost[..., 1]
    if (price <= 0).any():
        raise ValueError("Expected strict independent loss on every weak reversal")
    rates = (gain[..., 1] / price).ravel()
    ids = np.argsort(-rates)
    cut = np.searchsorted(price.ravel()[ids].cumsum(), 0.01)
    lam = max(0.0, rates[ids[cut]]) if cut < len(ids) else 0.0
    return lam * 0.01 + (gain - lam * cost).max(-1).sum()


def panel(x, q):
    low = q - 0.05
    high = q + 0.05
    if not (low[0] > high[1] and low[1] > 0.5 and high[0] < 1):
        raise ValueError("Unordered intervals")
    a = reliability(low[0])
    b0, b1 = reliability(low[1]), reliability(high[1])
    weights = [extract(f) for f in x]
    polys = [coefficients(a, b0, b1, w) for w in weights]
    lower = np.array([float(lower_bound(poly)) for poly in polys])
    corners = np.array([[u, v] for u in (low[0], high[0]) for v in (low[1], high[1])])
    actual = np.stack(
        [np.einsum("mko,rko->mr", x, changes(y, 20)[..., 1]) for y in corners]
    )
    losses = np.array(
        [
            float(b1) * sum(comb(20, k) * z for k, z in enumerate(w)) / (4 * 2**20)
            for w in weights
        ]
    )
    np.testing.assert_allclose(actual[:, :, 0], actual[:, :, 2], rtol=0, atol=1e-12)
    np.testing.assert_allclose((-actual[:, :, 1]).max(0), losses, rtol=0, atol=1e-12)
    if (lower > actual[:, :, 0].min(0) + 1e-12).any():
        raise ValueError("Infeasible continuous lower bound")
    # Both corners have the lowest strong accuracy. The cost corner also
    # maximizes weak independent loss for a fresh-count-only policy.
    dual = np.array(
        [
            [ceiling(v, corners[1], use_old) for v in corners[:2]]
            for use_old in (False, True)
        ]
    )
    upper = dual.min(-1)
    gap = upper - lower[-1]
    if gap.min() < -1e-12 or upper[0] > upper[1] + 1e-12 or losses[-1] > 0.01 + 1e-12:
        raise ValueError("Inconsistent bounds")
    return {
        "lower": lower,
        "cornerPerformance": actual,
        "worstLoss": losses,
        "coefficient": np.asarray(polys, dtype=float),
        "dual": dual,
        "upper": upper,
        "gap": gap,
        "optimal": abs(gap) <= 1e-10,
        "originalFails": np.asarray(losses[0] > 0.01 + 1e-12),
    }


def report():
    if PINS[6894] != LOCK:
        raise ValueError("Forecast lock differs")
    x = io.load(src.DEST, LOCK)
    rows = [
        panel(y, np.array(q))
        for y, q in zip(x["flip"], ((0.9, 0.75), (0.8, 0.625)), strict=True)
    ]
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    np.testing.assert_allclose(x["corner"], out["dual"][:, 0], atol=1e-12, rtol=0)
    return {
        "run": 6895,
        "registration": REG,
        "sources": [PINS[6894]],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.METHODS,
        "layout": "Continuous lower gain and worst independent loss by nominal panel and method. Upper bound and gap by panel then new-only or historical information. Corner performance by panel, low-low/low-high/high-low/high-high, method, positive/independent/negative relative gain. Only the robust candidate is tested against both ceilings.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
