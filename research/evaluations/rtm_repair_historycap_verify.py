"""R6897. Integer bivariate Bernstein enclosure and full-action corner replay."""

from fractions import Fraction as F
from math import comb, lcm

import numpy as np
import rtm_repair_historycap_policy as src
from rtm_repair_losslimit_verify import changes

io, PINS, REG = src.io, src.PINS, src.REG
LOCK = "3fb56a1025623042262a37bea99764edc90fb5bdb7a40bbfbc08097b6a8b6340"
COMMIT = "718f981a20e0ff34cdbb0b53f02bac05a02a7f70"
DEST = src.file(6897, "verify")


def multipliers(lo, hi, d=37):
    """Integer matrix of Bernstein coefficients of x^r on [lo/20,hi/20]."""
    multiple = lcm(*(comb(d, r) for r in range(d + 1)))
    rows = []
    for j in range(d + 1):
        # Coefficient j of x^r averages products of r out of j upper and d-j lower endpoints.
        term = np.convolve(
            np.array([comb(j, k) * int(hi) ** k for k in range(j + 1)], dtype=object),
            np.array(
                [comb(d - j, k) * int(lo) ** k for k in range(d - j + 1)], dtype=object
            ),
        )
        rows.append(
            [
                int(t) * (multiple // comb(d, r)) * 20 ** (d - r)
                for r, t in enumerate(term)
            ]
        )
    return np.asarray(rows, dtype=object), multiple * 20**d


def powers(n):
    """Unnormalized coefficient rows for (1+ab)^i (1-ab)^(n-i)."""
    out = []
    for i in range(n + 1):
        a = np.array([comb(i, j) for j in range(i + 1)], dtype=object)
        b = np.array(
            [comb(n - i, j) * (-1) ** j for j in range(n - i + 1)], dtype=object
        )
        out.append(np.convolve(a, b))
    return np.asarray(out, dtype=object)


def enclosure(data):
    denominator = int(data["den"].item())
    w = np.array([int(z) for z in data["num"].flat], dtype=object).reshape(17, 21)
    if (
        denominator <= 0
        or not ((w >= 0) & (w <= denominator)).all()
        or w[:, 10].any()
        or not np.array_equal(w, w[::-1])
        or not np.array_equal(w, w[:, ::-1])
    ):
        raise ValueError("Invalid probability table or broken symmetry")
    np.testing.assert_array_equal(
        np.array([float(F(v, denominator)) for v in w.flat]).reshape(w.shape),
        data["flip"],
    )
    # Row symmetry allows P_old(i|+) under either past sign. Column symmetry
    # reflects the negative current sign to the positive one.
    both = np.zeros(37, dtype=object)
    signed = np.zeros(37, dtype=object)
    independent = np.zeros(17, dtype=object)
    for i, k in np.ndindex(w.shape):
        x = comb(16, i) * comb(20, k) * w[i, k]
        both[i + k] += x
        signed[i + k] += x * ((k > 10) - (k < 10))
        independent[i] += x
    p = powers(36)
    left, right = signed @ p, both @ p
    loss = independent @ powers(16)
    a, da = multipliers(10, 14)
    b, db = multipliers(3, 7)
    gain = (a[:, 1:] * left) @ b[:, :-1].T - (a[:, :-1] * right) @ b[:, 1:].T
    cost = (a[:, :17] * loss) @ b[:, 1:18].T
    common = denominator * (2**38) * da * db
    return gain, cost, common


def corners(flip):
    out = []
    for a, b in ((0.5, 0.15), (0.5, 0.35), (0.7, 0.15), (0.7, 0.35)):
        q = (1 + np.array([a, b])) / 2
        delta = changes(q, 20)[..., 1]
        conflict = ((np.arange(21) - 10)[:, None] * np.array([1, -1, -1, 1])) < 0
        action = flip[:, :, None] * conflict
        observed = []
        for direction in (-1, 1):
            p = (1 + direction * a * b) / 2
            law = np.array(
                [comb(16, i) * p**i * (1 - p) ** (16 - i) for i in range(17)]
            )
            observed.append(np.einsum("i,ijk,rjk->r", law, action, delta))
        out.append(observed)
    return np.asarray(out)


def verify(data, prior):
    g, c, d = enclosure(data)
    lower = F(g.min(), d)
    loss = F(c.max(), d)
    actual = corners(data["flip"])
    replay = np.stack([z[::37, ::37].ravel() / d for z in (g, c)], axis=1).astype(float)
    expected = np.stack([replay[:, 0], -replay[:, 1], replay[:, 0]], axis=-1)
    err = abs(actual - expected[:, None]).max()
    if err > 1e-12:
        raise ValueError("Direct enumeration disagrees with polynomial corners")
    bound = prior["upper"][1, 1]
    gap = bound - float(lower)
    return {
        "gain": np.asarray(float(lower)),
        "loss": np.asarray(float(loss)),
        "exact": np.array([str(lower), str(loss)]),
        "replayError": np.asarray(err),
        "corners": actual,
        "gainCoefficients": np.asarray(g / d, float),
        "lossCoefficients": np.asarray(c / d, float),
        "upper": np.asarray(bound),
        "gap": np.asarray(gap),
        "gainOverFresh": np.asarray(float(lower) - prior["upper"][1, 0]),
        "extremaAtCorners": np.asarray(
            [g.min() == g[::37, ::37].min(), c.max() == c[::37, ::37].max()]
        ),
        "passed": np.asarray(abs(gap) <= 1e-10 and loss <= F(1, 100)),
    }


def report():
    if PINS[6896] != LOCK:
        raise ValueError("Changed policy")
    data = io.load(src.DEST, LOCK)
    prior = io.load(src.src.file(6895, "verify"), PINS[6895])
    return {
        "run": 6897,
        "registration": REG,
        "sources": [PINS[6895], PINS[6896]],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Exact bivariate coefficient bounds for gain under either coupling and loss under independence. Corners by lower/lower, lower/upper, upper/lower, upper/upper then old direction and current +1,0,-1.",
    }, verify(data, prior)


if __name__ == "__main__":
    io.save(DEST, *report())
