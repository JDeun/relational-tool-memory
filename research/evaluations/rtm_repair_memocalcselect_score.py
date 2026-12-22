"""R7838. Compare selective pooling and reading only the more reliable episode."""

import numpy as np
import rtm_repair_memocalcaudit_policy as unknown
import rtm_repair_memocalcselect_policy as p
import rtm_repair_memocalctrust_policy as known
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "98e96cbf64e0ec04a64b5107a014d36034780104ba5f1e797ead4888fe886575"
COMMIT = "923204f194ea978a3221e49b928cca2a5ecca4a2"
DEST = p.file(7838, "score")


def paths(v, route, h, b):
    result = np.stack([v[:, :, h, 0], v[:, :, b, 1], v[:, :, b, 2 + (h != b)]], -1)
    return np.take_along_axis(
        result[:, :, :, None, :], route[None, :, h, b, None], axis=-1
    )


def outcomes(v, route, drift, quality, prob):
    # Only the anchor preference is uncertain. Sample it after marginalizing
    # the audit history, independently of both current observation errors.
    prior = prob[:, None, None, :, :, None, None]
    y = np.zeros((len(prob), 2, 64, len(drift), len(quality), 9, 8))
    for truth, past_error, fresh_error in np.ndindex(2, 2, 2):
        a = drift if past_error else 1 - drift
        b = 1 - quality if fresh_error else quality
        weights = a[:, None] * b[None, :] / 2
        margin = paths(v, route, truth ^ past_error, truth ^ fresh_error)
        base = margin[..., 0, :][:, :, None, None]
        alt = margin[..., 1, :][:, :, None, None]
        selected = base + prior * (alt - base)
        y += weights[..., None, None] * (1 + (1 - 2 * truth) * selected) / 2
    return y.reshape(len(prob), 2, 16, 4, len(drift), len(quality), 9, 8).mean(3)


def evaluate(z, a, x):
    v = z["vote"]
    r = x["route"]
    if (
        r.shape != (64, 2, 2, 2, 8)
        or not np.isin(r, [0, 1, 2]).all()
        or v.shape != (2, 64, 2, 4, 9)
        or not np.isin(v, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid votes or routing")
    prob = known.QUALITY >= 1 - known.DRIFT[:, None]
    k = outcomes(v, r, known.DRIFT, known.QUALITY, prob[None].astype(float))[0]
    u = outcomes(v, r, unknown.DRIFT, unknown.QUALITY, a["accept"][..., 0])
    g = 0.5 * (k.mean((2, 3)) + u.mean((0, 3, 4)))
    diff = g[:, :, 0, :1] - g[:, :, 0, 1:3]
    other = g[:, :, :1, 0] - g[:, :, [1, 2, 3, 7, 8], 0]
    gain = diff.mean(1)
    stable = (k[:, :, 0, 2, 0, 0] - k[:, :, 0, 2, 0, 1]).mean(1)
    t = adjusted(diff)
    alt = adjusted(other)
    keep = (
        (t <= 0.05).all(1)
        & (gain >= np.array([0.005, 0.01])).all(1)
        & (stable >= -0.005)
    )
    superior = (alt <= 0.05).all(1) & (other.mean(1) >= 0.02).all(1)
    return {
        "known": k,
        "unknown": u,
        "groups": g,
        "overall": g.mean(1),
        "gain": gain,
        "stable": stable,
        "adjusted": t,
        "againstDirect": alt,
        "keep": keep,
        "superior": superior,
    }


def report():
    if PINS[7837] != LOCK:
        raise ValueError("Modified selection")
    return {
        "run": 7838,
        "registration": p.REG,
        "sources": [PINS[7825], PINS[7834], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Known and estimated reliability conditions as R7829 and R7835. Groups use equal weight for known and estimated regimes. Model, family, readout, routing.",
    }, evaluate(
        io.load(src.file(7825, "policy"), PINS[7825]),
        io.load(unknown.DEST, PINS[7834]),
        io.load(p.DEST, LOCK),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
