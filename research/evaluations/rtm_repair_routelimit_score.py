"""R7244. Bound the best common advantage even with the test answers revealed."""

import numpy as np
import rtm_repair_routelimit_policy as p

io, PINS = p.io, p.PINS
LOCK = "014ebdb2092303e8d2bee547a6fce9c4c37cb8268a0db5b8087fef9ba9114d71"
COMMIT = "6b60b2115ecc8e07c4af7302045ea017b37c26e0"
DEST = p.file(7244, "score")
STEPS = 1024


def mixtures(diff, w):
    """Each side responds to running integer counts of its opponent's pure moves."""
    n, m, k = diff.shape
    x = np.zeros((n, m), np.int32)
    y = np.zeros(k, np.int32)
    y[0] = 1
    total = np.zeros((n, k), np.int32)
    score = diff[:, :, 0].astype(np.int32)
    for _ in range(STEPS):
        a = np.argmax(score, axis=1)
        x[np.arange(n), a] += 1
        total += diff[np.arange(n), a]
        b = np.argmin(np.sum(w[:, None] * total, axis=0))
        y[b] += 1
        score += diff[:, :, b]
    return x, y


def bounds(direct, action, w):
    # Integer half-points. A fixed comparator cancels when choosing among actions.
    best = np.argmax(w @ direct)
    internal = action[:, :, 0]
    diff = internal[:, :, None] - np.concatenate(
        (
            np.broadcast_to(direct[:, best, None, None], (*internal.shape, 1)),
            action[:, :, 1:],
        ),
        2,
    )
    x, y = mixtures(diff, w)
    left = np.einsum("n,nm,nmk->k", w, x / STEPS, diff).min() / 2
    right = w @ np.max(diff @ (y / (STEPS + 1)), axis=1) / 2
    if left > right + 1e-12:
        raise ValueError("Inconsistent bounds")
    return {
        "actions": x.reshape(4, 128, 3),
        "opponents": y,
        "lower": left,
        "upper": right,
        "oracle": w @ internal.max(1) / 2,
        "static": w @ direct[:, best] / 2,
    }


def evaluate(side, f):
    w = f["weight"].ravel()
    if not np.isin(side, [0, 1]).all() or (w < 0).any() or abs(w.sum() - 1) > 1e-12:
        raise ValueError("Invalid test weights or targets")
    sign = (1 - 2 * side.astype(int)).reshape(1, 1, 128, 1)
    direct = (1 + sign * f["direct"]).reshape(2, -1, 141)
    action = (1 + sign[..., None] * f["action"]).reshape(2, -1, 3, 82)
    pair = [
        bounds(d.astype(np.int8), a.astype(np.int8), w)
        for d, a in zip(direct, action, strict=True)
    ]
    result = {k: np.asarray([x[k] for x in pair]) for k in pair[0]}
    result["status"] = np.where(
        result["upper"] < 0.01 - 1e-12, -1, result["lower"] >= 0.01
    ).astype(np.int8)
    return result


def report():
    if PINS[7243] != LOCK:
        raise ValueError("Changed actions")
    f = io.load(p.DEST, LOCK)
    side = io.load(p.g.src.DEST, PINS[7225])["index"][:, 2]
    return {
        "run": 7244,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7225, 7243)],
        "freeze": LOCK,
        "commit": COMMIT,
        "steps": STEPS,
        "layout": "Certificates for the common expected hit margin over static and identically routed direct controls. Status -1 impossible, 0 unresolved, 1 feasible with answer access. Neither certificate is an inference policy.",
    }, evaluate(side, f)


if __name__ == "__main__":
    io.save(DEST, *report())
