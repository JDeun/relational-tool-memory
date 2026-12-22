"""R7406. Exact paired sign reversals with a single family of eight comparisons."""

import numpy as np
import rtm_repair_keycluster_policy as p

io, PINS, src = p.io, p.PINS, p.src
DEST = p.file(7406, "score")
LOCK = "9b75b198b5f44cb0679ae20ab02b5eae1e63ed7106d8bf54cd36904d3f1603f9"
COMMIT = "ae1a6acc4741b4619bb3d573711795df1018f9c8"


def tail(diff):
    if diff.shape != (32,) or diff.dtype.kind not in "iu" or np.max(abs(diff)) > 16:
        raise ValueError("Expected 32 bounded integer contrasts")
    law = np.ones(1, dtype=np.int64)
    for delta in abs(diff):
        law = np.pad(law, (0, 2 * delta)) + np.pad(law, (2 * delta, 0))
    if law.sum() != 2**32:
        raise ValueError("Lost sign assignments")
    return law[abs(diff).sum() + diff.sum() :].sum()


def holm(prob):
    a = prob.flatten()
    order = a.argsort(kind="stable")
    corrected = np.empty_like(a)
    corrected[order] = np.minimum(
        1, np.maximum.accumulate(a[order] * np.arange(len(order), 0, -1))
    )
    return corrected.reshape(prob.shape)


def evaluate(route, z):
    idx = z["events"]
    item = route[::2, 2][idx]
    label = (1 - 2 * item[..., None]) * np.array([1, -1])
    points = 1 + z["votes"][:, idx] * label[None, :, :, :, None]
    score = points.sum((2, 3))
    complete = (score == 16).sum(1)
    d = score[..., 3, None] - np.take(score, z["control"], axis=-1)
    exceed = np.apply_along_axis(tail, 1, d)
    adjusted = holm(exceed / (2**32))
    avg = d.mean(1) / 16
    omitted = (d.sum(1)[:, None] - d) / 496
    lang = points.reshape(2, 32, 2, 2, 2, 9).mean((1, 3, 4)) / 2
    positive = lang[..., 3, None] - np.take(lang, z["control"][:2], axis=-1)
    valid = (
        (adjusted <= z["alpha"])
        & (avg >= z["threshold"] - 1e-12)
        & (omitted.min(1) > 0)
        & z["passed"][:, None]
    )
    valid[:, :2] &= positive.min(1) > 1e-12
    return {
        "score": score,
        "complete": complete,
        "diff": d,
        "exceed": exceed,
        "adjusted": adjusted,
        "valid": valid,
    }


def inputs():
    if LOCK != PINS[7405]:
        raise ValueError("Changed comparisons")
    return io.load(src.DEST, PINS[7399])["route"], io.load(p.DEST, LOCK)


def report():
    return {
        "run": 7406,
        "registration": p.REG,
        "sources": [PINS[7399], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Score out of 16 half-credit points and perfect item count per method. Copy minus neutral, number, name, ridge. Exact one-sided assignment counts and adjusted probabilities.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
