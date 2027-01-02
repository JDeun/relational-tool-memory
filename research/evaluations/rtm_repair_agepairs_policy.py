"""R6957. Estimate evidence aging without cause labels or target outcomes."""

import numpy as np
import rtm_repair_relayflip_policy as flip

io, PINS = flip.io, flip.PINS
REG = "bb459c51780a375a4fdcc477e4767cd31761fbbc"
METHODS = ("flip", "explicit", "explicit_off", "explicit_blank", "route", "lexical")
SWITCH = np.array([0, 1, 3, 4, 5, 7, 8], dtype=float) / 8
SIZES = (0, 4, 32)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-agepairs-{label}.json"


DEST = file(6957, "policy")


def histories():
    return np.asarray(
        [
            (a, b, m - a - b)
            for m in SIZES
            for a in range(m + 1)
            for b in range(m + 1 - a)
        ],
        dtype=np.int64,
    )


def pattern(s):
    s = np.asarray(s, dtype=float)
    if not np.isfinite(s).all() or (s < 0).any() or (s > 1).any():
        raise ValueError("Not a transition probability")
    return np.stack([8 - 8 * s, 12 + 16 * s, 29 - 8 * s], axis=-1) / 49


def posterior(counts):
    if (
        counts.ndim != 2
        or counts.shape[1] != 3
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or (counts.sum(-1) > 32).any()
    ):
        raise ValueError("Invalid pilot counts")
    # Each likelihood is a degree <=32 polynomial in s. Order 20 also
    # integrates the first moment exactly (up to floating point).
    t, w = np.polynomial.legendre.leggauss(20)
    grid = (t + 1) / 2
    mass = (pattern(grid)[None, :, :] ** counts[:, None, :]).prod(-1) * w
    value = mass @ grid / mass.sum(-1)
    value[counts.sum(-1) == 0] = 0.5
    return value


def expected_sign(bits, route, d, s):
    if not np.isin(bits, [-1, 0, 1]).all() or not np.isfinite(route).all():
        raise ValueError("Bad read")
    u, v = bits[..., 0], bits[..., 1]
    before = np.where(u * v < 0, 1.0, np.where(u * v > 0, 0.3, 0.5))
    current = s + (1 - 2 * s) * before
    a = 0.5 + 0.3 * current
    b = 0.5 - (4 / 3) * current
    return (u * (a + b) + d * route.clip(-1, 1) * (a - b)) / 2


def decide(bits, route, estimates):
    if bits.shape != (2, 6, 1024, 2) or route.shape != bits.shape[:-1]:
        raise ValueError("Missing transfer conditions")
    d = flip.read.layer.rows(64)[:, 0]
    answers = np.empty((2, 6, len(estimates), 1024), dtype=np.int8)
    for j, s in enumerate(estimates):
        answers[:, :, j] = flip.read.vote(expected_sign(bits, route, d, s))
    # Preserve R6936's displayed order, strong side, polarity, ticket and z.
    index = flip.read.base.unpack(np.arange(1024)).astype(int)
    return answers[..., index]


def report():
    prior = io.load(flip.DEST, PINS[6954])
    plain = io.load(flip.data.file(6951, "policy"), PINS[6951])

    def readers(k):
        return np.concatenate(
            [prior[k][:, [0, 6]], plain[k][:, [8, 9, 10, 11]]], axis=1
        )

    counts = histories()
    estimates = np.concatenate((posterior(counts), SWITCH))
    choice = decide(readers("sign"), readers("route"), estimates)
    # At s=0 this must recover all six original decision tables.
    np.testing.assert_array_equal(choice[:, :, len(counts)], readers("choice"))
    return {
        "run": 6957,
        "registration": REG,
        "sources": [PINS[6951], PINS[6954]],
        "methods": METHODS,
        "pilotPairs": SIZES,
        "layout": "Forecasts by model, reader, posterior or reference s, order, stronger tool, polarity, ticket, observed z. Last seven estimates span all switch references. Counts: both negative, different, both positive.",
    }, {"switch": SWITCH, "counts": counts, "estimate": estimates, "choice": choice}


if __name__ == "__main__":
    io.save(DEST, *report())
