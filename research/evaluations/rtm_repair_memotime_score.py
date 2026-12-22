"""R7546. Rate-weighted utility under paired reversal of record arrival order."""

import numpy as np
import rtm_repair_memotime_policy as p
from rtm_repair_memobind_score import exact, holm

io, PINS = p.io, p.PINS
DEST = p.file(7546, "score")
LOCK = "10bd3b52d38fbc1379123b3bafb8a82d0d572a08eb1689c07f0a73c48e4a5e31"
COMMIT = "4c6b48b19e1f93ab4900a145b191b95f6104d377"


def evaluate(z):
    v = z["choices"]
    if (
        v.shape != (2, 7, 32, 8, 2, 2, 5)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
        or not np.array_equal(z["order"], p.ORDER)
        or not np.array_equal(z["rates"], p.RATES)
        or z["error"].shape != (32, 2, 2, 2, 2)
        or z["error"].any()
        or not np.array_equal(v[..., 0, 0], v[..., 1, 0])
    ):
        raise ValueError("Not a symmetric joint reader")
    latest = np.array([[1, -1], [-1, 1]])
    aligned = v * latest[..., None]
    # If the latest record is correct with chance r, expected half-credit
    # is (1 + (2r-1)*alignment)/2 over the only two possible truths.
    utility = (1 + (2 * p.RATES - 1)[:, None] * aligned[..., None, :]) / 2
    acc = utility.mean((2, 3, 4, 5))
    np.testing.assert_allclose(acc[..., 0], 0.5, atol=1e-12, rtol=0)
    ceiling = np.maximum(p.RATES, 1 - p.RATES)
    if (acc > ceiling[:, None] + 1e-12).any():
        raise ValueError("Hidden state leak")
    language = utility.reshape(2, 7, 32, 2, 4, 2, 2, 3, 5).mean((2, 4, 5, 6))
    # All paired differences at r=.8 share the same positive factor .3.
    # Strip it before exact enumeration to preserve ties.
    difference = aligned[:, 0, ..., 4] - aligned[:, 0, ..., 1]
    per = difference.sum((2, 3, 4))
    styles = per.reshape(2, 2, 16).sum(1)
    pv = np.apply_along_axis(exact, 1, styles) / 65536
    adj = holm(pv)
    passed = (
        (adj <= 0.05)
        & (acc[:, 0, 0, 4] - acc[:, 0, 0, 1] >= 0.01 - 1e-12)
        & (language[:, 0, :, 0, 4] - language[:, 0, :, 0, 1] > 1e-12).all(1)
    )
    return {
        "accuracy": acc,
        "language": language,
        "ceiling": ceiling,
        "p": pv,
        "adjusted": adj,
        "passed": passed,
        "styles": styles,
    }


def report():
    if LOCK != PINS[7545]:
        raise ValueError("Changed choices")
    return {
        "run": 7546,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, reader, probability that latest is correct, method. Conditional on exactly one of the two inputs returning the correct rule. Ties half credit. Holm over both feedback comparisons.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
