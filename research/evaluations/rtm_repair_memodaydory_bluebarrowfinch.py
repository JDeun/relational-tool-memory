"""Value of two interventions for joint accuracy with shared evidence."""

import json

import numpy as np
import rtm_repair_memodaydory_bayshorerook as g
import rtm_repair_memodaydory_mistybankmartin as a
from rtm_repair_memodaydory_mistybankmartin import q

SEEDS = range(158601001, 158601005)


def channel(model, context):
    rows = [np.full(4, 1 - a.AGREE)]
    for side in (0, 1):
        p = np.where(q.STATES[:, context] == side, model.high, model.low)
        rows.extend([a.AGREE * t / 2 for t in (p, 1 - p)])
    return np.stack(rows)


def objective(p, model, x, y):
    left = channel(model, x)
    right = channel(model, y)
    sign = a.SIGN[:, 1]

    def block(L, R):
        return (L @ p) @ R.T

    z = block(left, right)
    m = block(left * sign, right)
    n = block(left, right * sign)
    k = block(left * sign, right * sign)
    A, B, C = a.A, a.B, a.C
    v = (
        (A + B) ** 2 * z
        + A * C * (abs(m) + abs(n))
        + np.maximum(B * C * abs(m + n) + C * C * k, B * C * abs(m - n) - C * C * k)
    )
    err = float(abs(z.sum((1, 2)) - 1).max())
    return v.sum((1, 2)), err


def literal(p, model, x, y):
    # Mass of being correct and seeing an agreement, or each possible mismatch decision.
    a0 = 0.55 * 0.78 + 0.45 * 0.78 * 0.42
    up = 0.45 * 0.78 * 0.58
    down = 0.45 * 0.42 * 0.22
    options = [
        np.full((1, 4), a0),
        np.where(q.STATES[:, 1][None, :] == np.arange(2)[:, None], up, down),
    ]
    out = np.zeros(len(p))
    for L in channel(model, x):
        for R in channel(model, y):
            post = L[:, None] * p * R
            for A in options:
                for B in options:
                    out += ((A @ post) @ B.T).max((1, 2))
    return out


def trial(seed, k, model, n=2048):
    rng = np.random.default_rng(seed)
    peers = a.world(rng, 7 * n, np.full(14 * n, k % 2, dtype=np.uint8), k >= 4)
    dev = g.Device(rng, n, k in (1, 2, 5))
    history = dev.past()
    prior = a.weights(model, peers.record())
    p = a.posterior(model, prior, history)
    choices = []
    error = 0.0
    for x, y in ((1, 0), (0, 1), (0, 0)):
        v, e = objective(p, model, x, y)
        error = max(error, e, float(abs(literal(p[:16], model, x, y) - v[:16]).max()))
        choices.append(v)
    assert error < 2e-12
    v = np.column_stack(choices)
    coin = rng.random(n) < 0.5
    marginal = np.stack([p.sum(2), p.sum(1)], 1).reshape(-1, 4)
    old = g.value(model, marginal, 1) - g.value(model, marginal, 0)
    confidence = abs(marginal @ a.SIGN[:, 1])
    moves = {
        "memory": g.pick(v[:, :2].ravel(), coin),
        "origin": g.pick(old, coin),
        "weak": g.pick(-confidence, coin),
        "random": g.pick(0 * confidence, coin),
        "previous": np.zeros(2 * n, bool),
    }
    pred = {}
    stats = {}
    for name, move in moves.items():
        if name != "previous":
            assert np.all(move.reshape(n, 2).sum(1) == 1)
        log = dev.final(history, move)
        after = a.posterior(model, prior, log)
        ans, ind, _, _ = a.decide(after, dev.x)
        pred[name] = ans
        if name == "memory":
            pred["single"] = ind
            pred["unlinked"] = q.choose(
                dev.x, q.margin(model._replace(switch=0.5), log, dev.x)
            )
        ix = move[1::2].astype(int) if name != "previous" else np.full(n, 2)
        val = v[np.arange(n), ix]
        if name == "memory":
            best = val
        gap = best - val
        if name != "previous":
            assert gap.min() >= -1.01e-12
        stats[name] = [
            int(
                np.any(
                    move.reshape(-1, 2) != moves["memory"].reshape(-1, 2), axis=1
                ).sum()
            ),
            float(gap.sum()),
            float(gap @ gap),
        ]
    assert peers.calls == 112 * n
    return {
        "error": error,
        "scores": dev.grade(pred),
        "stats": stats,
        "tie": int((abs(v[:, 0] - v[:, 1]) <= 1e-12).sum()),
    }


def batch(seed):
    model = q.fit(seed)
    return [model, [trial(seed + k * 100, k, model) for k in range(6)]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
