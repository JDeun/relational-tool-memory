"""R7549. Aggregate certified displays in both option orders."""

import numpy as np
import rtm_repair_memoflat_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7549, "score")
LOCK = "491a911295f089034e7cb62e8bd91137fbbd65d758a9d0a8a389f596db5211a9"
COMMIT = "8a7fc1a365be267da2963f1c880750ab04642095"


def evaluate(z):
    s = z["status"]
    if (
        s.shape != (2, 7, 2, 1024)
        or not np.isin(s, (0, 1, 2)).all()
        or not np.array_equal(z["fixed"], p.FIXED)
    ):
        raise ValueError("Invalid certificate")
    n = np.stack([(s == j).sum((2, 3)) for j in range(3)], -1)
    confirmed = (s.reshape(2, 7, 2, 512, 2) < 2).all(-1)
    pairs = confirmed.sum((2, 3))
    return {
        "counts": n,
        "pairs": pairs,
        "complete": pairs == 1024,
        "prediction": (pairs[:, :2] >= 0.99 * 1024).all(1),
    }


def report():
    if LOCK != PINS[7548]:
        raise ValueError("Unfrozen certificates")
    return {
        "run": 7549,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Counts by status per 2048 displays and confirmed choices per 1024 paired displays. Prediction uses clean and wrong-past conditions.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
