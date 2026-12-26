"""R7439. Test the preregistered joint memory against five paired controls."""

import numpy as np
import rtm_repair_apimemo_policy as p
from rtm_repair_keycluster_score import holm, tail

io, PINS, src = p.io, p.PINS, p.src
LOCK = "25118776af3ae540428a1692bbe78c31599d413a4fe162013fc82e68a91d47d7"
COMMIT = "88fd8a414ce152c748ae806f248474d5f3c3c28e"
DEST = src.file(7439, "score")


def evaluate(z):
    votes = np.asarray(z["votes"])
    if (
        votes.shape != (2, 32, 2, 2, 17)
        or votes.dtype.kind != "i"
        or not np.isin(votes, [-1, 0, 1]).all()
        or not np.array_equal(z["control"], [0, 1, 2, 3, 15])
        or not np.array_equal(z["threshold"], [0.05, 0.01, 0.01, 0.01, 0.01])
    ):
        raise ValueError("Unexpected votes or comparison design")
    points = 1 + votes * np.array([[1], [-1]])
    score = points.sum((2, 3))
    lang = points.mean((1, 3)) / 2
    domains = score.reshape(2, 2, 16, 17).mean(2) / 8
    diff = score[..., 4, None] - score[..., z["control"]]
    omitted = (diff.sum(1, keepdims=True) - diff) / (31 * 8)
    exceed = np.apply_along_axis(tail, 1, diff)
    adjusted = holm(exceed / 2**32)
    valid = (
        (adjusted <= 0.05)
        & (diff.mean(1) / 8 >= z["threshold"] - 1e-12)
        & (omitted.min(1) > 0)
        & z["passed"][:, None]
    )
    valid[:, 0] &= (lang[..., 4] > lang[..., 0]).all(1)
    return {
        "score": score,
        "lang": lang,
        "domains": domains,
        "diff": diff,
        "omitted": omitted,
        "exceed": exceed,
        "adjusted": adjusted,
        "valid": valid,
    }


def report():
    if LOCK != PINS[7438]:
        raise ValueError("Changed frozen predictions")
    return {
        "run": 7439,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Pair totals in half-points out of eight. Language and domain accuracies. Joint minus neutral, text, individual, pooled, direct. Exact one-sided sign counts with one Holm family across both models.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
