"""R7501. Exact extrema under arbitrary within-tool dependence."""

import numpy as np
import rtm_repair_memocouple_policy as p
from rtm_repair_memoprior_score import exposure

io, PINS = p.io, p.PINS
DEST = p.file(7501, "score")
LOCK = "14bb755213bc841949cf25da9ab27571e99a4d658934b4dda244f9f0e60f9b2b"
COMMIT = "a8fd84fce0e964ef8aa2e9d200cd61b890f6b1aa"


def pooled(scores, a, b, c):
    weights = np.array([[1 - a - b + c, b - c], [a - c, c]])
    return np.einsum("riabm,ab->rim", scores, weights)


def evaluate(z):
    scores = exposure(z["votes"])
    weights = z["allocation"]
    if (
        weights.shape != (5, 16, 2, 3)
        or not np.isfinite(weights).all()
        or weights.min() < -1e-13
    ):
        raise ValueError("Invalid audit allocation")
    np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-13, rtol=0)
    # Complementation must hold for every tool, action and reader separately.
    np.testing.assert_array_equal(
        scores + scores[:, :, ::-1, ::-1, :], np.ones_like(scores)
    )
    kept = np.ones((8, 32))
    kept[np.arange(8)[:, None], np.arange(32).reshape(4, 8).T] = 0
    result = np.zeros((3, 2, 5, 8, 16, 2))
    reference = np.zeros((3, 2, 5, 3))
    for i, (a, b) in enumerate(p.prior.RATES):
        for swap, (u, v) in enumerate(((a, b), (b, a))):
            test = pooled(scores, u, v, 0.0)
            np.testing.assert_allclose(
                test, pooled(scores, u, v, min(u, v)), rtol=0, atol=1e-14
            )
            fixed = np.einsum("rim,fi->rfm", test, kept) / 28
            reference[:, swap, i] = fixed.mean(1)
            result[:, swap, i] = np.einsum(
                "rfm,vtm->rfvt", fixed - fixed[..., :1], weights[i]
            )
    # Shared corners constrain the four slots to the same setting across folds.
    # Disjoint audit tools allow eight separate vertex choices in the free case.
    gain = result.mean(3)
    bounds = np.stack([gain.min(3), gain.max(3)], -1).mean(2)
    free = np.stack([result.min(4), result.max(4)], -1).mean((2, 3))
    np.testing.assert_allclose(
        reference[:, 0].mean(1), reference[:, 1].mean(1), atol=1e-13, rtol=0
    )
    fixed = reference[:, 0].mean(1)
    worst = free[:, 0, 0, 0]
    valid = (worst >= 0.01 - 1e-13) & (
        fixed[:, 0] + worst > fixed[:, 1:].max(1) + 1e-13
    )
    return {
        "gain": gain,
        "bounds": bounds,
        "freeBounds": free,
        "fixed": fixed,
        "valid": valid,
        "negative": free[:, 1, 0, 1] < -1e-13,
    }


def report():
    if LOCK != PINS[7500]:
        raise ValueError("Unfrozen corners")
    return {
        "run": 7501,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Readers, persistence or reversal, thresholds two and one, lower and upper gains. Free bounds allow a separate corner for every disjoint group of four tools. Tolerance 1e-13 at decision boundaries.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
