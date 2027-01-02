"""What is the expected value of a fresh sensor reading after the first report?"""

import json

import numpy as np

SEEDS = range(52801001, 52801033)
LAWS = (
    (0.45, (0.9, 0.8, 0.7)),
    (0.60, (0.7, 0.95, 0.6)),
    (0.80, (0.6, 0.6, 0.65)),
    (0.35, (0.55, 0.95, 0.9)),
)
COST = 0.04


def prior(p):
    return np.array([p, (1 - p) / 2, (1 - p) / 2])


def history(rng, law, n):
    p, v = law
    a = np.array(v)
    t = np.where(np.eye(3, dtype=bool), a[:, None], 1 - a[:, None])
    t = t[rng.permutation(3)]
    t = np.where(rng.integers(2, size=(3, 1)), 1 - t, t)
    fitted = (
        prior((1 + rng.binomial(n, p)) / (2 + n)),
        (1 + rng.binomial(n, t)) / (2 + n),
    )
    return fitted, (prior(p), t)


def first(state):
    _, t = state
    return np.abs(t[:, 0] - t[:, 1:].mean(1)).argmax()


def evidence(state, f):
    p, t = state
    m = p[None, :] * np.stack([1 - t[f], t[f]])
    z = m[:, None, None, :] * np.stack([1 - t, t], axis=1)[None, :, :, :]
    return m, z


def values(state, f):
    m, z = evidence(state, f)
    gains = z.max(3).sum(2) - COST * m.sum(1, keepdims=True)
    return np.column_stack([m, gains])


def policy(v, mode):
    stop = v[:, :3].argmax(1)
    ask = v[:, 3:].argmax(1) + 3
    if mode == "stop":
        return stop
    if mode == "ask":
        return ask
    if mode == "fixed":
        return ask if v[:, 3:].max(1).sum() > v[:, :3].max(1).sum() else stop
    return v.argmax(1)


def score(truth, fit, f, action):
    m, z = evidence(truth, f)
    best = evidence(fit, f)[1].argmax(3)
    hit = cost = 0.0
    for y, a in enumerate(action):
        if a < 3:
            hit += m[y, a]
        else:
            hit += z[y, a - 3, np.arange(2), best[y, a - 3]].sum()
            cost += m[y].sum()
    return np.array([(1 + 2 * hit) / 3, hit, cost, hit - COST * cost])


def compare(fit, true):
    f = first(fit)
    ans = []
    for mode in ("stop", "ask", "fixed", "branch", "truth"):
        known = true if mode == "truth" else fit
        ans.append(score(true, known, f, policy(values(known, f), mode)))
    return np.asarray(ans)


def trial(seed):
    rng = np.random.default_rng(seed)
    return [
        [
            np.mean([compare(*history(rng, law, n)) for _ in range(12)], 0)
            .round(10)
            .tolist()
            for law in LAWS
        ]
        for n in (8, 64)
    ]


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
