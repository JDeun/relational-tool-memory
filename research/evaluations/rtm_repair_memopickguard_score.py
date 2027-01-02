"""R7856. Test protection when checks are accurate and costs when they fail."""

import numpy as np
import rtm_repair_memopickguard_policy as p
import rtm_repair_memopickrisk_score as prev
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "5994361ed54ac1ef5b0ecb85fd8ff9bd2c04fd86a37d376ccc8a280f2620deca"
COMMIT = "d645fe73d723513bc81988149a55000459209679"
DEST = p.file(7856, "score")


def comparisons(g):
    if g.shape != (2, 2, 16, 2, 5, 9) or not ((g >= -1e-12) & (g <= 1 + 1e-12)).all():
        raise ValueError("Invalid groups")
    rate = g.mean((0, 3))
    avg = rate.mean(2)
    byrate = rate[..., 0] - rate[..., 4]
    tests = np.stack(
        [byrate[..., 4], avg[..., 0] - avg[..., 6], avg[..., 0] - avg[..., 5]], -1
    )
    path = avg[..., :1] - avg[..., 7:9]
    a, b = adjusted(tests), adjusted(path)
    loss = byrate[..., 0].mean(1)
    gain = tests.mean(1)
    keep = (gain >= [0.02, 0.01, 0.005]).all(1) & (loss >= -0.01) & (a <= 0.05).all(1)
    useful = (path.mean(1) >= 0.02).all(1) & (b <= 0.05).all(1)
    return {
        "groups": g,
        "summary": g.mean((2, 3, 4)),
        "gain": gain,
        "byRate": byrate.mean(1),
        "adjusted": a,
        "contribution": path.mean(1),
        "againstDirect": b,
        "keep": keep,
        "useful": useful,
    }


def evaluate(z, reference, original, x):
    # Only the four routing probabilities change. Reuse the exact same
    # observation law as R7853, including the forced and direct controls.
    g = prev.evaluate(z, {**reference, **x})["groups"]
    np.testing.assert_array_equal(g[..., 4:7], original["groups"][..., 4:7])
    g[..., 4:7] = original["groups"][..., [0, 1, 4]]
    return comparisons(g)


def report():
    if PINS[7855] != LOCK:
        raise ValueError("Changed policy")
    ids = (7843, 7852, 7853, 7855)
    paths = (
        src.file(7843, "policy"),
        p.prior.DEST,
        p.prior.file(7853, "score"),
        p.DEST,
    )
    return {
        "run": 7856,
        "registration": p.REG,
        "sources": [PINS[n] for n in ids],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "R7853 axes. Gain at 95% against original, average against learned and average against reliability. Low-quality constraint at 55%.",
    }, evaluate(*(io.load(f, PINS[n]) for f, n in zip(paths, ids, strict=True)))


if __name__ == "__main__":
    io.save(DEST, *report())
