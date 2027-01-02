"""R6960. Identical lagged observations can require opposite decisions."""

from fractions import Fraction as F

import numpy as np
import rtm_repair_echo_law as echo

io, PINS = echo.io, echo.PINS
REG = "dcdb352c6570386559cc983c1031403201b57550"
DESIGNS = ("lag", "sync", "replay")
SIZES = (8, 32)
WORLDS = ((F(1), F(29, 50), False), (F(2, 5), F(1), False), (F(2, 5), F(1), True))
R = F(2, 7)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-probequality-{label}.json"


DEST = file(6960, "law")


def cells(cov):
    double = R**2 + cov
    row = (double, 2 * (R - double), 1 - 2 * R + double)
    if sum(row) != 1 or min(row) < 0:
        raise ValueError("Infeasible pair law")
    return row


def world(t, s, persistent):
    if not 0 <= t <= 1 or not 0 <= s <= 1:
        raise ValueError("Invalid transmission or switch rate")
    # Distinct, conditionally independent records share only a latent cause.
    # Rereading one exact record also shares its unobserved original bit.
    same = (R * t) ** 2
    repeat = R * (1 - R) * (1 if persistent else t**2)
    pattern = (cells(same * (1 - 2 * s)), cells(same), cells(repeat))
    effect = t * (1 - 2 * s)
    p = (F(1, 2) + effect / 2, F(1, 2) - effect / 5)
    mu = tuple((F(1, 2) + F(3, 10) * e, F(1, 2) - F(4, 3) * e) for e in p)
    return pattern, effect, mu


def rational(items):
    return np.array(
        [[[v.numerator, v.denominator] for v in r] for r in items], dtype=np.int64
    )


def report():
    law = io.load(echo.DEST, PINS[6926])
    np.testing.assert_allclose(law["mass"][:, 2, 0], [0, 4 / 7], rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        law["mu"], [[0.5, 0.5], [0.8, -5 / 6]], rtol=0, atol=1e-14
    )
    patterns, effect, mu = zip(*(world(*args) for args in WORLDS), strict=True)
    if patterns[0][0] != patterns[1][0] or patterns[1][0] != patterns[2][0]:
        raise ValueError("Lagged histories must coincide")
    if not mu[0][0][1] < 0 < mu[1][0][1] or mu[1] != mu[2]:
        raise ValueError("Expected a change of the optimal weak-tool decision")
    # Excess accuracy attainable by knowing the world on this one cell.
    blind = abs((mu[0][0][1] + mu[1][0][1]) / 2)
    informed = (abs(mu[0][0][1]) + abs(mu[1][0][1])) / 2
    gain = R * F(1, 2) * (informed - blind) / 2
    return {
        "run": 6960,
        "registration": REG,
        "sources": [PINS[6926]],
        "designs": DESIGNS,
        "worlds": [[str(t), str(s), p] for t, s, p in WORLDS],
        "layout": "Pattern by world, design, both negative/mixed/both positive. mu by world, observed signal and strong/weak target given positive strong read. Fractions are numerator and denominator. Ceiling gain assumes known ticket target.",
    }, {
        "pattern": np.asarray(patterns, dtype=float),
        "exact": np.stack([rational(p) for p in patterns]),
        "effect": np.asarray(effect, dtype=float),
        "mu": np.asarray(mu, dtype=float),
        "exactMu": np.stack([rational(x) for x in mu]),
        "targetGain": np.asarray(float(gain)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
