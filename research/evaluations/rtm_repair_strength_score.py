"""R6887. Grade the frozen responses on the previously opened development set."""

import numpy as np
import rtm_repair_strength_run as src
from rtm_repair_binding_score import hits

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6887, "score")
LOCK = "ceb2026f14db821843aa3a1a8f0923ef1ab9966a7fa5cac1a7b3950fb2f779fd"
COMMIT = "d605aafce8269c603a040ea1f189a8d94dc537b5"


def grade(data, prior):
    pairs = prior["pairs"]
    if pairs.shape != (6, 2, 2, 2) or not np.array_equal(
        np.sort(pairs.flat), np.arange(48)
    ):
        raise ValueError("Missing development pairs")
    label = np.empty(48)
    label[pairs] = [1, -1]
    score = data["score"]
    baseline = np.stack([data["tangent"], data["off"]])
    if (
        score.shape != (3, 3, 48)
        or baseline.shape != (2, 48)
        or not np.isfinite(score).all()
        or not np.isfinite(baseline).all()
    ):
        raise ValueError("Bad scores")
    hit = hits(score * label)
    rate = hit.mean(-1)
    controls = hits(baseline * label)
    np.testing.assert_array_equal(hit[2, 0], prior["hit"][1, 0])
    np.testing.assert_array_equal(controls, prior["hit"][1, [1, 3]])
    change = hit[:, :, None] - controls
    pairs_hit = hits(score[..., pairs[..., 0]] - score[..., pairs[..., 1]])
    target = max(0.6, float(prior["rate"][1, 1:].max()) + 0.01)
    return {
        "pairs": pairs,
        "hit": hit,
        "rate": rate,
        "pairRate": pairs_hit.mean((-1, -2, -3)),
        "bestPrior": np.asarray(prior["rate"][1, 1:].max()),
        "target": np.asarray(target),
        "candidate": rate[:, 1] >= target - 1e-12,
        "controls": controls,
        "wins": (change > 0).sum(-1),
        "losses": (change < 0).sum(-1),
    }


def report():
    if PINS[6886] != LOCK:
        raise ValueError("Unregistered predictions")
    data = io.load(src.file(6886, "policy"), LOCK)
    prev = io.load(src.source.file(6883, "score"), PINS[6883])
    return {
        "run": 6887,
        "registration": REG,
        "sources": [PINS[6883], PINS[6886]],
        "freeze": LOCK,
        "commit": COMMIT,
        "levels": src.LEVELS,
        "layout": "Development accuracy by strength, then gradient mean, live mean, zero. Win/loss adds old tangent and off controls. Candidate checks the live threshold only.",
    }, grade(data, prev)


if __name__ == "__main__":
    io.save(DEST, *report())
