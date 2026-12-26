"""R7495. Exact source-transfer curves over calibration counts and test reliabilities."""

from math import comb

import numpy as np
import rtm_repair_memoprior_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7495, "score")
LOCK = "d24ac4bdf70b8f2501294034a14c7921e952d80829dbafa55f292a8a1eece7c1"
COMMIT = "a8fd84fce0e964ef8aa2e9d200cd61b890f6b1aa"


def counts(rate):
    return np.array([comb(4, i) * rate**i * (1 - rate) ** (4 - i) for i in range(5)])


def allocation(plan, a, b):
    prob = counts(a)[:, None] * counts(b)[None, :]
    weights = np.einsum("ij,ijkm->km", prob, np.eye(3)[plan])
    np.testing.assert_allclose(weights.sum(-1), 1.0, atol=1e-13, rtol=0)
    return weights


def exposure(v):
    if v.shape != (3, 32, 2, 2, 2, 2, 2, 2, 2, 3) or not np.isin(v, (-1, 0, 1)).all():
        raise ValueError("Unexpected panel")
    utility = (1 + v * np.array([1, -1])[:, None, None, None]) / 2
    selected = utility.reshape(3, 32, 2, 4, 2, 2, 2, 2, 3)[:, :, :, [0, 3]]
    return selected.mean((2, 3, 4, 5))


def crossing(gains):
    a, b = gains[:, 0], gains[:, 1]
    # -1 denotes no isolated zero within [0,1], including constant curves.
    candidate = np.divide(
        a, a - b, out=np.full_like(a, -1.0), where=np.abs(a - b) > 1e-12
    )
    return np.where((candidate >= 0) & (candidate <= 1), candidate, -1.0)


def evaluate(z):
    if (
        not np.array_equal(z["groups"], np.arange(32).reshape(4, 8).T)
        or not np.array_equal(z["rates"], p.RATES)
        or not np.array_equal(z["methods"], p.METHODS)
    ):
        raise ValueError("Changed calibration")
    if (
        z["plan"].shape != (5, 5, 2)
        or z["disagreements"].shape != (8, 4, 2, 2, 2)
        or not (z["disagreements"] == [0, 1]).all()
    ):
        raise ValueError("Expected exact checks")
    scores = exposure(z["votes"])
    kept = np.ones((8, 32), bool)
    kept[np.arange(8)[:, None], z["groups"]] = False
    folds = np.empty((3, 2, 5, 6, 8))
    probs = np.empty((5, 2, 3))
    for j, (a, b) in enumerate(z["rates"]):
        probs[j] = allocation(z["plan"], a, b)
        for shift, (past, check) in enumerate(((a, b), (b, a))):
            weights = np.outer([1 - past, past], [1 - check, check])
            per_item = np.einsum("ab,riabm->rim", weights, scores)
            oracle = 0 if past == check else 1 if past < check else 2
            choice = np.vstack([probs[j], np.eye(3), np.eye(3)[oracle]])
            folds[:, shift, j] = (
                np.einsum("rim,km,fi->rkf", per_item, choice, kept) / 28
            )
    expected = folds.mean(-1)
    means = expected.mean(2)
    contrasts = expected[..., 0] - expected[..., 2]
    gain = contrasts.mean(2)
    strong = contrasts[:, :, [0, 4]].mean(2)
    # Within each fold all four tools from that group are excluded.
    excluded = (folds[:, 0, :, 0] - folds[:, 0, :, 2]).mean(1)
    good = (
        (gain[:, 0] >= 0.01)
        & (means[:, 0, 0, None] > means[:, 0, 3:5]).all(1)
        & (excluded.min(1) > 0)
    )
    return {
        "folds": folds,
        "expected": expected,
        "means": means,
        "transferGain": gain,
        "worst": contrasts[:, 1].min(1),
        "strong": strong,
        "switch": crossing(gain),
        "switchStrong": crossing(strong),
        "omitMin": excluded.min(1),
        "selection": probs,
        "valid": good,
        "prediction": (strong[:, 0] >= 0.01) & (strong[:, 1] < 0),
    }


def report():
    if LOCK != PINS[7494]:
        raise ValueError("Unfrozen reliability policy")
    return {
        "run": 7495,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Reader, stable/reversal, calibration rates, policy, held-out audit group. Exact binomial calibration and test flag products. Switch is the reversal probability for zero expected gain vs keeping both. Minus one marks no isolated crossing.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
