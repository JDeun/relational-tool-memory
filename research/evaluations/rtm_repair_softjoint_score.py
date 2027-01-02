"""R7166. Compare joint prediction to hard receipts and matched marginal beliefs."""

import numpy as np
import rtm_repair_softjoint_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7166, "score")
LOCK = "81489263089677993e4f422da8adb218e7cc2cba5ed802272e7cd0d96f2250a9"
COMMIT = "a78c5b6d840e4a02c93a225cf05f66e024d0a9c4"
GAPS = ("hard", "product", "original", "late", "direct", "vsLateGain", "vsDirectGain")
EPS = 1e-12


def contrasts(z):
    primary = z[..., 2, 23]
    gain = z[..., 2, :] - z[..., 1, :]
    return np.stack(
        [
            primary - z[..., 0, 23],
            primary - z[..., 1, 23],
            primary - z[..., 0].max(-1),
            primary - z[..., 24].max(-1),
            primary - z[..., 1:23].max((-2, -1)),
            gain[..., 23] - gain[..., 24],
            gain[..., 23] - gain[..., 1:23].max(-1),
        ],
        -1,
    )


def evaluate(decision, index, passed):
    if (
        decision.shape != (2, 4, 2, 2, 2, 3, 25, 128)
        or not np.isin(decision, [-1, 0, 1]).all()
        or index.shape != (128, 3)
        or not np.isin(index[:, 1:], (0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid prediction panel")
    slots = index[:, :2] @ np.array([2, 1])
    if not np.array_equal(np.sort(slots), np.repeat(np.arange(16), 8)):
        raise ValueError("Unbalanced slot assignments")
    points = 1 + decision.astype(np.int64) * (1 - 2 * index[:, 2])
    weights = np.array([4, 1])
    independent = np.outer(weights, weights)
    shared = 5 * np.diag(weights)
    channel = np.stack(
        [independent + j * ((shared - independent) // 4) for j in range(5)]
    )
    by_pair = np.stack([points[..., index[:, 0] == g].sum(-1) for g in range(8)])
    # A point is half a hit. First variant is uniform. Marginalize over
    # error outcomes and initial archive condition before taking maxima.
    partial = np.einsum("cbt,gmwvbtdr->gcwmdr", channel, by_pair)
    total = np.einsum("iw,gcwmdr->gicmdr", p.p.cal.MIX, partial)
    pool = total.sum(0)
    mean = pool / (100 * 25 * 2 * 2 * 128)
    delta = contrasts(mean.mean(1))
    leave = contrasts((pool[None] - total).mean(2) / (100 * 25 * 2 * 2 * 112))
    accepted = (delta[0] >= 0.01 - EPS) & (leave[:, 0].min(0) > EPS) & passed[:, None]
    return {
        "mean": mean,
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "both": accepted.all(0),
    }


def report():
    if PINS[7165] != LOCK:
        raise ValueError("Changed mixture predictions")
    decisions = io.load(p.DEST, LOCK)["decision"]
    src = p.p.panel.src
    data = io.load(src.DEST, PINS[7153])
    passed = io.load(src.file(7158, "verify"), PINS[7158])["passed"]
    result = evaluate(decisions, data["index"], passed)
    return {
        "run": 7166,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7153, 7158, 7165)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.METHODS,
        "readers": p.READERS,
        "gaps": GAPS,
        "layout": "Expected accuracy by archive mixture, persistence, backbone, method and reader. Take maxima after averaging persistence. Last two gaps compare joint minus product gains.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
