"""R7467. Paired exact tests for relevance routing and the internal write."""

import numpy as np
import rtm_repair_memoroute_policy as p
from rtm_repair_keycluster_score import holm

io, PINS, src = p.io, p.PINS, p.src
LOCK = "4068042042292a3c435b8a957147670b9f6ccfb61c9561906792f078a7db3a2c"
COMMIT = "7deecc88125a3c61bb58f94a3f853cf3b79efaf7"
DEST = src.file(7467, "score")


def exact(diff):
    if diff.shape != (32,) or diff.dtype.kind != "i" or (abs(diff) > 128).any():
        raise ValueError("Expected signed pair totals")
    counts = np.ones(1, np.int64)
    for step in abs(diff):
        counts = np.pad(counts, (0, 2 * step)) + np.pad(counts, (2 * step, 0))
    coords = np.arange(len(counts)) - abs(diff).sum()
    if counts.sum() != 2**32:
        raise ValueError("Incomplete sign assignments")
    return counts[abs(coords) >= abs(diff.sum())].sum()


def evaluate(z):
    votes = z["votes"]
    if (
        votes.shape != (2, 32, 4, 2, 2, 2, 2, 8)
        or votes.dtype.kind != "i"
        or not np.isin(votes, [-1, 0, 1]).all()
        or not np.array_equal(z["methods"], p.METHODS)
    ):
        raise ValueError("Changed choices")
    scores = z["hidden"]
    char = z["char"]
    if (
        scores.shape != votes.shape[:-2]
        or char.shape != (4, 2, 2)
        or not (np.isfinite(scores).all() and np.isfinite(char).all())
    ):
        raise ValueError("Changed routes")
    sources = np.array([False, True])
    correct = (scores > p.EPS) == sources
    lexical = (char > p.EPS) == sources
    routing = np.vstack([correct.mean((1, 2, 4, 5)), lexical.mean((0, 2))])
    target = np.where(
        sources[:, None], np.array([1, -1]), np.array([1, -1])[:, None, None]
    )
    points = 1 + votes * target[..., None]
    pair = points.sum((2, 3, 4, 5, 6))
    total = pair.mean(1) / 128
    by_route = points.mean((1, 2, 3, 4, 6)) / 2
    initial = points[..., 0, :, 0] == 2
    kept = initial & (points[..., 0, :, 2] == 2)
    preserve = kept.sum((1, 2, 3, 4, 5)) / initial.sum((1, 2, 3, 4, 5)).clip(1)
    diff = pair[..., 2, None] - pair[..., [0, 1, 5]]
    adjusted = holm(np.apply_along_axis(exact, 1, diff) / 2**32)
    gain = by_route[:, 1, 1] - by_route[:, 1, 0]
    recovered = by_route[:, 1, 2] - by_route[:, 1, 0]
    passed = (adjusted <= 0.05) & (diff.mean(1) / 128 >= 0.02)
    valid = (
        (routing[:2].mean(1) >= 0.80)
        & (routing[:2].min(1) >= 0.70)
        & (preserve >= 0.90)
        & (gain > 0)
        & (recovered >= 0.90 * gain)
        & passed[:, :2].all(1)
    )
    return {
        "accuracy": total,
        "byRoute": by_route,
        "routing": routing,
        "preserve": preserve,
        "adjusted": adjusted,
        "pair": pair,
        "byStyle": correct.mean((1, 4, 5)),
        "bySource": correct.mean((1, 2, 3, 4)),
        "charStyle": lexical.mean(-1),
        "gain": gain,
        "recovered": recovered,
        "valid": valid,
        "unique": valid & passed[:, 2],
        "comparison": passed,
    }


def report():
    if LOCK != PINS[7466]:
        raise ValueError("Unfrozen predictions")
    return {
        "run": 7467,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Per-language source accuracy, preservation under S, recovery under F, and benefits vs off, always and conditionally direct across 32 paired sign reversals. Holm covers all six two-sided tests.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
