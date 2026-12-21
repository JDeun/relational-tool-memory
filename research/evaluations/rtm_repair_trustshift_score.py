"""R6890. Exact enumeration of transfer, false trust and revalidation."""

from math import comb

import numpy as np
import rtm_repair_trustshift_policy as src

io, PINS, REG = src.io, src.PINS, src.REG
LOCK = "14dee3fa83bb87005b89b5fb4295b686f72b9bab7718eb52a57f521c8eadcce3"
COMMIT = "627b38160a773adc7c1ba6ea9a397dd7436d6ac6"
DEST = src.file(6890, "score")
EPS = 1e-12


def binomial(n, k, p):
    if ((k < 0) | (k > n)).any() or not 0 <= p <= 1:
        raise ValueError("Invalid binomial parameters")
    ways = np.array([comb(int(a), int(b)) for a, b in zip(n, k, strict=True)])
    return ways * p**k * (1 - p) ** (n - k)


def losses(prob, quality, c):
    """Probabilities conditional on each of four observed pairs."""
    target = src.SIGNS
    observed = src.SIGNS
    joint = (1 + c * target.prod(-1)) / 4
    check = np.where(target[:, None] == observed[None], quality, 1 - quality).prod(-1)
    w = joint[:, None] * check
    np.testing.assert_allclose(w.sum(), 1, atol=1e-14)
    predicted = prob[:, :, None]
    correct = (1 + target[None, None, :, None, :]) / 2
    margin = (predicted - 0.5) * target[None, None, :, None, :]
    accuracy = np.where(abs(margin) <= EPS, 0.5, margin > 0)
    brier = (predicted - correct) ** 2
    return np.stack(
        [np.einsum("ij,nmijt->nmt", w, z) for z in (accuracy, brier)], axis=-1
    )


def integrate(index, prob, oracle, quality):
    i, n, k = index.T
    r = np.prod(2 * quality - 1)
    counts = np.eye(src.WINDOW + 1)[n]
    aggregate = np.zeros((3, src.WINDOW + 1, 6, 2, 2))
    norm_error = 0.0
    for j, c in enumerate(src.RELATIONS):
        limit = np.broadcast_to(oracle[j], (len(i), 1, 4, 2))
        observed = losses(np.concatenate((prob, limit), axis=1), quality, c)
        for old in (-1, 1):
            base = binomial(np.full_like(i, src.PAST), i, (1 + r * old) / 2)
            current = binomial(n, k, (1 + r * c) / 2)
            mass = (counts * (base * current)[:, None]).T
            norm_error = max(norm_error, abs(mass.sum(-1) - 1).max())
            split = src.CASES.index(
                "independent" if c == 0 else ("same" if c == old else "opposite")
            )
            aggregate[split] += (mass @ observed.reshape(len(i), -1)).reshape(
                src.WINDOW + 1, 6, 2, 2
            ) / 2
    if norm_error > 1e-12:
        raise ArithmeticError("Missing probability mass")
    return aggregate, norm_error


def evaluate(x):
    rows = []
    errors = []
    first = []
    for j, q in enumerate(src.QUALITY):
        p = x["prob"][j]
        if not np.isfinite(p).all() or not ((0 <= p) & (p <= 1)).all():
            raise ValueError("Invalid probabilities")
        own = src.SIGNS
        agreement = (p - 0.5) * own
        if (agreement[..., 0] <= EPS).any():
            raise ValueError("Weaker reading overturned stronger one")
        reversal = (agreement[:, 4, :, 1] < -EPS).any(-1)
        possible = x["index"][reversal, 1]
        first.append(int(possible.min()) if len(possible) else -1)
        v, e = integrate(x["index"], p, x["oracle"][j], q)
        errors.append(e)
        rows.append(v)
    raw = np.stack(rows)
    hit, brier = raw.mean(-2).transpose(4, 0, 1, 2, 3)
    average = brier.mean(1)
    np.testing.assert_allclose(average[:, 0, 0], average[:, 0, 4], atol=1e-12, rtol=0)
    if (hit[..., :5] > hit[..., 5:] + EPS).any() or (
        brier[..., :5] < brier[..., 5:] - EPS
    ).any():
        raise ValueError("Known coupling optimum violated")
    return {
        "accuracy": hit,
        "brier": brier,
        "individual": raw,
        "normalizationError": np.asarray(errors),
        "first": np.asarray(first),
        "freshBest": (average[:, :, 4] <= average[:, :, :5].min(-1) + EPS),
        "oppositePass": hit[:, 2, -1, 4] - hit[:, 2, -1, 1] >= 0.01 - EPS,
        "samePass": hit[:, 0, -1, 4] > hit[:, 0, -1, 0] + EPS,
    }


def report():
    if PINS[6889] != LOCK:
        raise ValueError("Wrong precommit")
    x = io.load(src.DEST, LOCK)
    return {
        "run": 6890,
        "registration": REG,
        "sources": [PINS[6889]],
        "freeze": LOCK,
        "commit": COMMIT,
        "quality": src.QUALITY.tolist(),
        "methods": (*src.READERS, "known"),
        "cases": src.CASES,
        "layout": "Accuracy and Brier by quality, relationship change, audit count 0..20 and method. Individual appends tool then metric. Known reveals the current relationship. First is the first possible override by fresh evidence, not a guaranteed stopping time.",
    }, evaluate(x)


if __name__ == "__main__":
    io.save(DEST, *report())
