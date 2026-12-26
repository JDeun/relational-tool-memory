"""SAGE identifies a fixed cause across fresh events, without predicting X or Y.

The intervention test sees only whether U == D, even when M is available.
Forcing L positive still leaves the sharing coin random. With L hidden we
average over a fresh link on each event before forming the binomial law.
"""

from fractions import Fraction
from itertools import product
from math import comb


def _outcomes(q: Fraction, *, flipped: bool):
    """Couple the two causes using the same X, E, F and final D noise G."""
    share = q * Fraction(3, 4)
    for x, e, f, g in product((-1, 1), repeat=4):
        mass = Fraction(
            (12 if e == 1 else 4) * (15 if f == 1 else 1) * (15 if g == 1 else 1),
            2 * 16**3,
        )
        u = x * e
        sent = -u if flipped else u
        yield u, x * e * g, sent * g, mass * share
        d = x * f * g
        yield u, d, d, mass * (1 - share)


def passive_identical() -> bool:
    """Check D+ pathwise, which also covers histories with A, B, C, M, V, K.

    These other observations use identical noise under both causes. A single
    interior q covers both sharing branches and every sign combination.
    """
    return all(
        common == forward
        for _, common, forward, _ in _outcomes(Fraction(1, 2), flipped=False)
    )


def agreement_probabilities(q: Fraction) -> tuple[Fraction, Fraction]:
    """Return P(U == D−) under common and forward, respectively."""
    common = forward = Fraction(0)
    for u, d_common, d_forward, mass in _outcomes(q, flipped=True):
        if u == d_common:
            common += mass
        if u == d_forward:
            forward += mass
    return common, forward


def binomial_error(n: int, common: Fraction, forward: Fraction) -> Fraction:
    """Equal-prior error of the optimal rule given n independent agreements.

    Each count contributes the smaller joint mass of cause and observation.
    Equal likelihoods give the same error for either decision.
    """
    return (
        sum(
            comb(n, k)
            * min(
                common**k * (1 - common) ** (n - k),
                forward**k * (1 - forward) ** (n - k),
            )
            for k in range(n + 1)
        )
        / 2
    )


def _curve(regime: str, q: Fraction) -> dict:
    common, forward = agreement_probabilities(q)
    errors = {n: binomial_error(n, common, forward) for n in range(1, 25)}
    return {
        "regime": regime,
        "q": str(q),
        "p_common": str(common),
        "p_forward": str(forward),
        "errors": {str(n): str(error) for n, error in errors.items()},
        "first_n_le_1pct": next(
            (n for n, error in errors.items() if error <= Fraction(1, 100)), None
        ),
    }


def report() -> dict:
    """Return exact fractions as strings and a null cutoff if 24 events fall short."""
    if not passive_identical():
        raise AssertionError("The two causes produce different passive histories")
    return {
        "passive_identical": True,
        "passive_error": "1/2",
        "interventions": [
            _curve("forced", Fraction(1)),
            *(
                _curve("hidden", q)
                for q in (Fraction(1, 5), Fraction(1, 2), Fraction(4, 5))
            ),
        ],
    }


if __name__ == "__main__":
    import json

    print(json.dumps(report(), sort_keys=True))
