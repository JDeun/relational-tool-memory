"""R7451. Compare the internal write to five controls across two frozen backbones."""

import numpy as np
import rtm_repair_memolearn_policy as p
from rtm_repair_keycluster_score import holm, tail

io, PINS, src = p.io, p.PINS, p.src
LOCK = "576ceb36558083de8e872c3a8def6e9307c04005b87e270957ae5ddc9ee7950d"
COMMIT = "79c39d852f199f565e26d5e35b143a86df2cbefc"
DEST = src.file(7451, "score")


def evaluate(z):
    votes, passed = np.asarray(z["votes"]), np.asarray(z["passed"])
    if (
        votes.shape != (2, 32, 2, 2, 13)
        or votes.dtype.kind != "i"
        or not np.isin(votes, (-1, 0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
        or not np.array_equal(z["control"], p.CONTROL)
        or not np.array_equal(z["threshold"], p.THRESHOLD)
    ):
        raise ValueError("Unexpected frozen votes, pass flags or comparison design")

    # Two languages and two worlds belong to the same operator pair.
    points = 1 + votes * np.array([[1], [-1]])
    score = points.sum((2, 3))
    lang = points.mean((1, 3)) / 2
    domains = score.reshape(2, 2, 16, 13).mean(2) / 8
    diff = score[..., 5, None] - score[..., :5]
    omitted = (diff.sum(1, keepdims=True) - diff) / (31 * 8)
    exceed = np.apply_along_axis(tail, 1, diff)
    adjusted = holm(exceed / 2**32)
    valid = (
        passed[:, None]
        & (adjusted <= 0.05)
        & (diff.mean(1) / 8 >= p.THRESHOLD - 1e-12)
        & (omitted.min(1) > 0)
        & (lang[..., 5, None] > lang[..., :5]).all(1)
    )

    labels = np.arange(32)
    labels[[16, 20, 19]] = [8, 9, 11]
    weights = (np.unique(labels)[:, None] == labels).astype(int)
    grouped = weights @ diff
    left = (grouped.sum(1, keepdims=True) - grouped) / (
        (32 - weights.sum(1))[:, None] * 8
    )
    padded = np.pad(grouped, ((0, 0), (0, 3), (0, 0)))
    cluster_p = holm(np.apply_along_axis(tail, 1, padded) / 2**32)
    return {
        "clusterHolm": cluster_p,
        "clusterOmitMin": left.min(1),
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
    if LOCK != PINS[7450]:
        raise ValueError("Changed frozen memory predictions")
    return {
        "run": 7451,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Pair totals out of eight half-points. Method 5 minus neutral, text, cosine, direct learned and external learned. Both languages must improve in each comparison. One Holm family for ten paired sign tests.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
