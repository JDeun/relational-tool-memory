"""R7889. Count ambiguous decisions, majority lookup ceiling and held-out accuracy."""

import numpy as np
import rtm_repair_memoprecisezero_policy as p

io, PINS, src = p.io, p.PINS, p.src
LOCK = "c8a8b7499dc7b2a1f7ab063ca5ff185d01dea1af47103abac035ba5e0073f806"
COMMIT = "7331a33ea4a320505d9b58f107890c5f244e9f3e"
DEST = p.file(7889, "score")


def ceiling(idx, t):
    counts = np.bincount(idx * 2 + t, minlength=2 * len(t)).reshape(-1, 2)
    return counts[counts.min(1) > 0].sum(), counts.max(1).sum()


def evaluate(z, x):
    v = z["vote"]
    if v.shape != (2, 64, 2, 2, 2, 17) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid votes")
    t = np.arange(256) % 2
    blank = x["blank"]
    ceilings = np.array(
        [[b.sum(), *ceiling(i, t)] for i, b in zip(x["classes"], blank, strict=True)]
    )
    clean = np.stack([v[:, :, :, j, j] for j in (0, 1)], 3).reshape(2, 256, 17)
    credit = (1 + clean * (1 - 2 * t[:, None])) / 2
    correct = np.stack([credit[:, b].sum(1) for b in (blank[0], ~blank[0])], 1)
    _, _, a, b, _ = np.unravel_index(x["index"], (64, 2, 2, 2, 2))
    np.testing.assert_array_equal(a, b)
    diagnostic = ((1 + x["diag"] * (1 - 2 * a[:, None])) / 2).sum(1)
    written = (x["norm"] > 0).sum(1)
    return {
        "ceilings": ceilings,
        "correct": correct,
        "diagnostic": diagnostic,
        "written": written,
        "rescue": (written == 36) & (diagnostic[:, 0] >= diagnostic[:, 8] + 2),
    }


def report():
    if LOCK != PINS[7888]:
        raise ValueError("Changed classes")
    return {
        "run": 7889,
        "registration": p.REG,
        "sources": [PINS[7885], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Columns blank, opposing labels at identical features, maximum correct per key. Correct counts by model, previously blank vs other, method. Prior diagnostic cases scored separately.",
    }, evaluate(io.load(src.file(7885, "policy"), PINS[7885]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
