"""Update the sign of conditional reliability from prior deployments."""

import json

import numpy as np
import rtm_repair_memodaydory_shorepinehawk as e
from rtm_repair_memodaydory_shorepinehawk import a, d

SEEDS = range(169301001, 169301005)


def history(seed, k, n):
    rng = np.random.default_rng(seed + 12000)
    shape = (8, 2 * n)
    means = rng.choice([-0.9, 0.9], shape)
    causes = np.where(rng.random(shape) < (1 + means) / 2, 1, -1)
    act = rng.integers(3, size=shape)
    orientation = (1, -1, np.where(np.arange(8)[:, None] < 4, 1, -1), 1)[k // 2]
    rho = d.COEF[0, act] + orientation * causes * d.COEF[1, act]
    source = 1.0
    try:
        code = rng.choice([-1.0, 1.0], shape)
        source = code
        reply = source * np.where(rng.random(shape) < (1 + rho) / 2, 1.0, -1.0)
    finally:
        source = 1.0
    assert source == 1.0
    return means, act, code * reply


def evidence(history, coef):
    means, act, reply = history
    alpha, delta = coef[:, act]
    return (1 + reply * (alpha + delta * means)) / (1 + reply * (alpha - delta * means))


def orient(coef, z):
    return np.stack(
        [np.broadcast_to(coef[0, :, None], (3, len(z))), coef[1, :, None] * z]
    )


def trial(seed, k, coef, n=2048):
    true = 1 if k < 2 else -1
    job = d.Joint(seed, 4 + k % 2, n, d.COEF * np.array([[1], [true]]))
    w = job.observe()
    lr = evidence(history(seed, k, n), coef)
    p = a.c.m.filter_state(lr, 0.1)
    ref = a.c.m.direct(lr, 0.1)
    strength = orient(coef, 2 * p - 1)
    act, ix, rows, val = e.selection(w, strength)
    check, _, wide, v = e.selection(w, orient(coef, 2 * ref - 1), e.expanded)
    assert np.array_equal(act, check)
    err = max(
        float(abs(p - ref).max()),
        float(abs(val - v).max()),
        *[float(abs(i - j).max()) for i, j in zip(rows, wide)],
    )
    options = d.controls(w, strength)
    for label, z in {
        "fixed": np.ones_like(p),
        "known": np.full_like(p, true),
        "flat": np.zeros_like(p),
        "two": 2 * a.c.m.filter_state(lr[-2:], 0) - 1,
        "static": 2 * a.c.m.filter_state(lr, 0) - 1,
    }.items():
        values = d.channels(w, orient(coef, z))
        options[label] = (values, a.choice(d.gains(w, values)))
    replies = {key: job.ask(i) for key, (_, i) in options.items()}
    y = job.ask(act)
    x = job.reveal()
    pred = {key: d.predict(w, t, i, replies[key], x) for key, (t, i) in options.items()}
    pred["memory"] = e.active_answer(w, x, act, y, ix, rows)
    pred["direct"] = e.active_answer(w, x, check, y, ix, wide)
    return job.score(
        pred,
        err,
        {
            "route": a.counts(act),
            "belief": [
                int((p > 0.5 + a.TOL).sum()),
                int((p < 0.5 - a.TOL).sum()),
                int((abs(p - 0.5) <= a.TOL).sum()),
            ],
        },
    )


def batch(seed):
    coef, _, stat = e.train(seed)
    return [stat, [trial(seed + 100 * k, k, coef) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
