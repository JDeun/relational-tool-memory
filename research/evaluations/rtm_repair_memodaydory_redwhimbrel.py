"""Distinguish normalized posterior mixing from reusing a Bayes factor."""

import json
from fractions import Fraction as Q

import numpy as np

SEEDS = range(112101001, 112101009)


def exact():
    q, e, l = Q(1, 3), Q(1, 4), Q(1, 4)
    z = q + (1 - q) * l
    f = e / (e + (1 - e) * z)
    one = q / (e + (1 - e) * z)
    two = q / (f + (1 - f) * z)
    assert one == f * q + (1 - f) * q / z and one > Q(1, 2) > two
    # An absorbing null starts after zero or more active devices.
    cases = [(Q(1, 5), Q(1, 4)), (Q(1, 4), Q(1, 5))]
    means = [[(1 - c) * (1 - h) ** t for t in (1, 2)] for h, c in cases]
    assert means[0][0] == means[1][0] and means[0][1] != means[1][1]
    return list(map(str, [z, f, one, two, *means[0], *means[1]]))


def mix(q, l, e):
    z = (q * l).sum(-1, keepdims=True)
    f = e / (e + (1 - e) * z)
    single = q * (e + (1 - e) * l) / (e + (1 - e) * z)
    valid = f * q + (1 - f) * q * l / z
    recycled = q * (f + (1 - f) * l) / (f + (1 - f) * z)
    square = q * (e + (1 - e) * z * l) / (e + (1 - e) * z * z)
    err = max(float(abs(single - valid).max()), float(abs(recycled - square).max()))
    assert err < 1e-12
    return single, recycled, err


def trial(seed):
    rng = np.random.default_rng(seed)
    q = rng.dirichlet(np.ones(96), 256)
    l = rng.uniform(0.02, 1.98, q.shape) * rng.uniform(0.15, 1.9, (256, 1))
    e = rng.uniform(0.05, 0.4, (256, 1))
    target = rng.choice([-1.0, 1.0], size=q.shape)
    p, r, err = mix(q, l, e)
    regret = (p * np.log(p / r)).sum(1)
    assert regret.min() >= -1.0e-12
    return [
        int((((p * target).sum(1) >= 0) != ((r * target).sum(1) >= 0)).sum()),
        float(regret.mean()),
        err,
    ]


def study(seeds=SEEDS):
    return {"exact": exact(), "rows": [trial(s) for s in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
