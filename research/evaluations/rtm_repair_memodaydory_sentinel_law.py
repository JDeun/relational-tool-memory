"""Rational reference for transferring a sentinel's evidence across panels.

The evidence event E is a differing pair of sentinel effects, and M is a
correct mirror forecast. The conditional rate theta of E and M is 1, 1/2
or 0 for S, I or A. Independent draw of the target class gives covariance
zero. Copying the class instead gives Var(theta), since outcomes on the two
panels are conditionally independent. Thus Cov(E,M) = r Var(theta).
"""

from fractions import Fraction as F
from math import comb

_ZERO = F(0)
_HALF = F(1, 2)
_ONE = F(1)
_WEIGHTS = {"shared": (_HALF, _HALF, _ZERO), "competing": (F(1, 4), _HALF, F(1, 4))}


def _mass(n, k, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def _draws(n, null, slope, r):
    """Yield draw mass and the five trust coefficients. The gate includes k."""
    tail = _ZERO
    for k in range(n, -1, -1):
        tail += _mass(n, k, null)
        estimate = min(_ONE, max(_ZERO, (F(k, n) - null) / slope))
        cautious = estimate / 2 if tail <= F(1, 20) else _ZERO
        yield (
            _mass(n, k, null + r * slope),
            {
                "base": _ZERO,
                "full": _ONE,
                "oracle": r,
                "estimate": estimate,
                "cautious": cautious,
            },
        )


def _reference(mu, variance, r, n):
    # E and M have equal marginal means. P(E=M) adds both diagonal cells.
    null = mu**2 + (1 - mu) ** 2
    slope = 2 * variance
    # Deviations from the prior conditional on pass and failure at r=1.
    yes = variance / mu
    no = -variance / (1 - mu)
    gain = variance**2 / (mu * (1 - mu))
    hit_pass = mu + r * yes
    hit_fail = mu + r * no
    # The Brier loss at coefficient u is
    # Var(M) + (u^2 - 2ru) Var(P(M|E, r=1)).
    # Calibration draws are independent of the evaluated sentinel pair.
    totals = {}
    for mass, coefficients in _draws(n, null, slope, r):
        for name, u in coefficients.items():
            stats = totals.setdefault(
                name, dict.fromkeys(("brier", "forced", "abstain", "meanTrust"), _ZERO)
            )
            stats["meanTrust"] += mass * u
            stats["brier"] += mass * (mu * (1 - mu) + (u**2 - 2 * r * u) * gain)
            for chance, delta, hit in ((mu, yes, hit_pass), (1 - mu, no, hit_fail)):
                q = mu + u * delta
                if q == _HALF:
                    stats["abstain"] += mass * chance
                    stats["forced"] += mass * chance * _HALF
                else:
                    stats["forced"] += mass * chance * (hit if q > _HALF else 1 - hit)
    return {
        "pass": mu,
        "base": mu,
        "hitPass": hit_pass,
        "hitFail": hit_fail,
        "train": null + r * slope,
        "gain": gain,
        "policies": totals,
    }


def exact(panel, r):
    """Return exact event probabilities and scores for 32 calibration pairs.

    meanTrust is E[u], not the marginal success rate of the mirror forecast.
    gain is the full-transfer Brier advantage, independent of the actual r.
    """
    if not isinstance(panel, str) or panel not in _WEIGHTS:
        raise ValueError("Unknown panel")
    if type(r) is not F or not _ZERO <= r <= _ONE:
        raise ValueError("Expected a Fraction in [0,1]")
    s, i, _ = _WEIGHTS[panel]
    mu = s + i / 2
    variance = s + i / 4 - mu**2
    return _reference(mu, variance, r, 32)
