"""Identify the four reset probabilities from earlier report pairs alone."""

import json

import numpy as np
from rtm_repair_memodaydory_rivergladejay import a, d, e

SEEDS = range(162101001, 162101005)
POS = np.array([[0.45, 0.05], [0.05, 0.45]])
NEG = POS[:, ::-1]
FLAT = np.full((2, 2), 0.25)
SHARED = np.eye(2) * 0.5


def truth():
    ch = d.law(5)
    return (1 - ch.copy) * np.outer(ch.src, ch.dst) + ch.copy * np.diag(ch.src)


def laws(K, n):
    mat = e.kernel(e.Fit(0.1, 0.7, K), n)
    keep = mat.sum(2).mean(1)
    reset = np.full(n, (1 - keep[0]) / (n - 1))
    reset[0] = keep[0]
    return np.column_stack([keep, reset])


def sample(rng, n, pi, D):
    state = rng.choice(4, n, p=pi.ravel())
    labels = np.column_stack([state // 2, state % 2])
    gap = (rng.random((n, 2, 1)) > np.cumsum(D.T, 1)[labels]).sum(2)
    return labels, gap


def regularize(t):
    v = np.maximum(t, 1.0e-6)
    return v / v.sum()


def score(D):
    diff = D[:, 1] - D[:, 0]
    avg = D.mean(1)
    return 0.5 + diff / avg / (diff @ (diff / avg))


def moments(w, freq):
    r = np.column_stack([1 - w, w])
    return r.T @ freq @ r


def estimate(D, obs, steps=64):
    n = len(D)
    freq = np.bincount(n * obs[:, 0] + obs[:, 1], minlength=n * n).reshape(n, n) / len(
        obs
    )
    impossible = D[:, 0] == 0
    alpha = D[impossible, 1].sum()
    coarse = regularize(moments(impossible / alpha, freq)) if alpha > 0 else FLAT.copy()
    linear = regularize(moments(score(D), freq))
    pi = linear.copy()
    for _ in range(steps):
        pi = regularize(pi * (D.T @ (freq / (D @ pi @ D.T)) @ D))
    return {"memory": pi, "linear": linear, "coarse": coarse}


def fit(seed, n, pi, K, count=8192):
    _, obs = sample(np.random.default_rng(seed + 30000), count, pi, laws(truth(), n))
    return estimate(laws(K, n), obs)


def proof(D, pi):
    exact = D @ pi @ D.T
    inv = np.linalg.pinv(D)
    eye = inv @ exact @ inv.T
    v = moments(score(D), exact)
    err = float(max(abs(v - pi).max(), abs(eye - pi).max()))
    assert err < 2.0e-12 and D[0, 0] == D[0, 1]
    return err


def trial(seed, k, n=2048):
    size = d.SIZE[k % 4]
    pi = POS if k < 4 else NEG
    D = laws(truth(), size)
    trained = fit(seed, size, pi, truth())
    y, obs = sample(np.random.default_rng(seed), n, pi, D)
    pred = {}
    for key, v in dict(**trained, flat=FLAT, positive=POS, ideal=pi).items():
        raw = v * D[obs[:, 0], :, None] * D[obs[:, 1], None, :]
        z = d.vote(d.norm(raw.reshape(n, 4)))
        pred[key] = np.column_stack([z // 2, z % 2]).ravel()
    return a.report(
        y.ravel(),
        y.ravel(),
        pred,
        error=proof(D, pi),
        params={tag: m.ravel().tolist() for tag, m in trained.items()},
        tied=int((obs == 0).sum()),
        changed=int((pred["memory"] != pred["flat"]).sum()),
        conflict=int((D[obs, 0] == 0).sum()),
    )


def batch(seed):
    return [0, [trial(seed + k * 100, k) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
