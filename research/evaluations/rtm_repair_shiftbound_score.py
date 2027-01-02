"""R7259. Bound the gain of a four-action selector against each fixed comparator."""

import numpy as np
import rtm_repair_shiftbound_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7259, "score")
LOCK = "98d828b57c9e7bba5b733ace19ef9ad496870dda5984a46414bc6368f16f2b71"
COMMIT = "8c0c3563cb81147b2b17644328e07d69f31b25ca"
_EPS = 1e-12


def evaluate(diff, added, weight, side, passed):
    if (
        diff.shape != (2, 4, 128, 3)
        or added.shape != (2, 4, 128, 243)
        or not np.isin(diff, range(-2, 3)).all()
        or not np.isin(added, range(-2, 3)).all()
        or diff[..., 0].any()
        or weight.shape != (4, 128)
        or not np.isfinite(weight).all()
        or (weight < 0).any()
        or not np.allclose(weight.sum(0), 1 / 128, atol=_EPS, rtol=0)
        or side.shape != (128,)
        or not np.isin(side, (0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError(
            "Invalid contrasts, ticket weights, answers or physical checks"
        )
    sign = (0.5 - side)[:, None]
    best = (diff * sign).max(-1)
    extended = np.maximum(best[..., None], added * sign)
    clean = np.zeros_like(weight, dtype=float)
    clean[0] = 1 / 128
    weights = np.stack((clean, weight))
    previous = np.einsum("mft,cft->cm", best, weights)
    bounds = np.einsum("mftj,cft->cmj", extended, weights)
    upper = bounds.min(-1)
    first = (bounds <= upper[..., None] + _EPS).argmax(-1)
    return {
        "previous": previous,
        "bounds": bounds,
        "upper": upper,
        "argmin": first,
        "below": (upper < 0.01 - _EPS) & passed,
        "passed": passed,
    }


def report():
    if PINS[7258] != LOCK:
        raise ValueError("Changed matched vote differences")
    fixed = io.load(p.DEST, LOCK)
    side = io.load(p.src.DEST, PINS[7252])["index"][:, 2]
    passed = io.load(p.src.file(7257, "verify"), PINS[7257])["passed"]
    return {
        "run": 7259,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7252, 7257, 7258)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Clean then selected inspections, by model. Three-action ceiling, four-action ceilings over 243 fixed controls, minimum and first zero-based minimizer within 1e-12. Below requires a verified ceiling under one percentage point.",
    }, evaluate(**fixed, side=side, passed=passed)


if __name__ == "__main__":
    io.save(DEST, *report())
