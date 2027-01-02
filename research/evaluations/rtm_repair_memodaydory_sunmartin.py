"""Low rank even and odd history predictors fitted from empirical executions."""

import json

import numpy as np
import rtm_repair_memodaydory_goldenquail as g

SEEDS = range(48301001, 48301004)


def key(r):
    return (r[..., 1:] * r[..., :-1] < 0) @ np.array([16, 8, 4, 2, 1])


K = key(g.R)


def expand(t):
    return g.R[:, :1] * t[K[:, None], K[None, :]]


def train(raw, label):
    ids = key(raw)
    norm = raw[:, :, 0] * label
    flat = ids * 32 + ids[:, ::-1]
    count = np.bincount(flat.ravel(), minlength=1024).reshape(32, 32)
    score = np.bincount(flat.ravel(), weights=norm.ravel(), minlength=1024).reshape(
        32, 32
    )
    return count, score


def approx(t, k):
    a, b, c = np.linalg.svd(t, full_matrices=False)
    return (a[:, :k] * b[:k]) @ c[:k]


def sample(rng, law, n):
    x, u = g.generate(rng, law, n)
    return x, u * np.where(rng.random((n, 1)) < 0.75, 1, -1)


def fits(x, y):
    c, s = train(x, y)
    means = s / np.maximum(c, 1)
    return {
        "self_only": expand(np.broadcast_to(s.sum(1)[:, None], s.shape)),
        "full": expand(s),
        "one": expand(approx(s, 1)),
        "three": expand(approx(s, 3)),
        "eight": expand(approx(s, 8)),
        "mean": expand(approx(means, 3)),
        "direct": g.matrix(g.factors(x)[1]),
    }


def calculate(t, v, ref):
    assert np.allclose(v, v[:, ::-1], atol=1.0e-10)
    assert np.allclose(v, -v[::-1], atol=1.0e-10)
    y = g.sign(np.where(abs(v) < 1.0e-12, 0.0, v))
    changes = [int((y != y[:, np.arange(64) ^ (1 << j)]).sum()) for j in range(6)]
    return {
        "metrics": g.grade(t, y, ref),
        "changed": changes,
        "ties": int((abs(v) < 1.0e-12).sum()),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    env = []
    for law in g.WORLDS:
        t = g.truth(law)
        arms = []
        for n in (4096, 65536):
            x, y = sample(rng, law, n)
            predictions = fits(x, y)
            ref = g.sign(predictions["self_only"])
            predictions.update(top=t[1])
            arms.append({k: calculate(t, v, ref) for k, v in predictions.items()})
        env.append(arms)
    return {"seed": seed, "env": env}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
