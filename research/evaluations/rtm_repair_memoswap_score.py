"""R7473. Check role binding on both headers of the very same request."""

import numpy as np
import rtm_repair_memoswap_policy as p

io, PINS, src = p.io, p.PINS, p.src
LOCK = "b26896aa962a6512df69cdbbdb52ae942edbd8e32cadfcb981897ba20181b818"
COMMIT = "bffd2f19c38a8f099c624e46677e02141f9751ec"
DEST = src.file(7473, "score")


def evaluate(z):
    g = z["gates"]
    v = z["votes"]
    if (
        g.shape != (2, 2, *p.SHAPE, 4)
        or g.dtype.kind != "b"
        or v.shape != (*g.shape[:-1], 2, 5, 3)
        or not np.isin(v, (-1, 0, 1)).all()
        or not np.array_equal(z["methods"], p.METHODS)
    ):
        raise ValueError("Unexpected header challenge")
    target = (
        np.array([False, True])
        ^ np.array([False, True])[:, None, None, None, None, None]
    )
    right = g == target[..., None]
    rates = right.mean((2, 3, 5, 6))
    both = right.all(1).mean((1, 2, 3, 4, 5))
    passed = (rates.min((1, 2)) >= 0.70) & (both >= 0.60)
    expected = np.where(
        target[..., None], np.array([1, -1]), np.array([1, -1])[:, None, None]
    )
    credit = (1 + v * expected[..., None, None]) / 2
    return {
        "byLanguage": rates,
        "both": both,
        "passed": passed,
        "byStyle": right.all(1).mean((1, 4, 5)),
        "byMapping": credit.mean((2, 3, 4, 5, 6, 7)),
        "accuracy": credit.mean((1, 2, 3, 4, 5, 6, 7)),
        "pairedChange": (g[:, 0] != g[:, 1]).mean((1, 2, 3, 4, 5)),
        "askGap": z["query"],
    }


def report():
    if PINS[7472] != LOCK:
        raise ValueError("Unexpected gate policy")
    return {
        "run": 7473,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Header and language rates plus joint success on matched assignments, then output accuracy by mapping, source policy, and choice mechanism. Diagnostic panel only.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
