"""Discover sparse residual polynomials and select a disjoint final intervention."""

import json
from functools import cache
from itertools import product

import numpy as np
import rtm_repair_memodaydory_fernfalcon as h
import rtm_repair_memodaydory_hillcrane as m

SEEDS = range(57601001, 57601013)
TEST = ((5, 0.15, 0.16), (6, 0.75, 0.45), (7, 0.3, 0.9), (8, 0.9, 1.7))
GRID = tuple(product((0.2, 0.5, 0.8), (0.2, 0.6, 1.4)))


@cache
def sizes(n):
    return np.array([a.bit_count() for a in range(1 << n)])


def prior(n, r, u):
    v = sizes(n)
    w = np.where(v >= 2, u ** (v - 2), 0.0)
    w = w / w.sum()
    return w, 1 - w @ w, r


@cache
def bank(n):
    return [prior(n, *q) for q in GRID]


def truth(rule, x):
    a, b = rule
    return (((x & a) == a) & (a != 0)).astype(int) ^ (((x & b) == b) & (b != 0)).astype(
        int
    )


def scene(rng, env):
    n, r, u = env
    w, _, _ = prior(n, r, u)
    if rng.random() < r:
        while True:
            pair = rng.choice(1 << n, 2, p=w)
            if pair[0] != pair[1]:
                break
        rule = tuple(sorted(map(int, pair)))
    else:
        rule = (0, int(rng.choice(1 << n, p=w)))
    linear = int(rng.integers(1 << n))
    const = int(rng.integers(2))

    def raw(xs):
        return const ^ (sizes(n)[xs & linear] & 1) ^ truth(rule, xs)

    order = rng.permutation(n)
    x = int(sum(1 << i for i in order[: rng.integers(3, n + 1)]))
    t = np.array([x, x ^ (1 << order[0]), x ^ (1 << order[1])])
    pool = rng.permutation(np.setdiff1d(m.atoms(n), t))
    scan = pool[:8]
    tests = pool[8:14]
    fields = (n, t, scan, tests, raw(np.r_[0, 1 << np.arange(n)]), raw(scan))
    z = raw(t)
    return fields, (int((z[0] ^ z[1:]) @ np.array([2, 1])), raw(tests), rule)


def identify(fields):
    n, t, scan, tests, base, y = fields
    linear = int((base[0] ^ base[1:]) @ (1 << np.arange(n)))

    def offset(xs):
        return base[0] ^ (sizes(n)[xs & linear] & 1)

    residual = y ^ offset(scan)
    code = m.encode(m.atoms(n), scan.tolist())
    rules = np.array(
        list(m.propose(code, m.index(code), int(residual @ (1 << np.arange(8)))))
    )
    rules = rules[rules[:, 1] > 0]
    values = np.array([*t, *tests])
    f = truth(rules.T[:, :, None], values) ^ offset(values)
    label = (f[:, 0:1] ^ f[:, 1:3]) @ np.array([2, 1])
    return rules, label, f[:, 3:], residual


def priors(rules, catalogue):
    i, j = rules.T
    return np.stack(
        [
            np.where(i == 0, (1 - r) * w[j], 2 * r * w[i] * w[j] / scale)
            for w, scale, r in catalogue
        ]
    )


def hist(weights, code, result):
    return np.stack(
        [
            np.stack(
                [np.bincount(code + 4 * k, weights=p, minlength=8) for k in result.T]
            ).reshape(6, 2, 4)
            for p in weights
        ]
    )


def analyze(fields, extra=None):
    n = fields[0]
    rules, label, res, residual = identify(fields)
    catalogue = bank(n)
    if extra is not None:
        catalogue = [*catalogue, prior(n, *extra)]
    p = priors(rules, catalogue)
    total = p[:9].sum(0)
    subset = np.argsort(-total, kind="stable")[:16]
    counts = hist(np.vstack([p, np.ones(len(label))]), label, res)
    small = hist(total[None, subset], label[subset], res[subset])[0]

    def norm(z):
        return z / z[0].sum()

    arms = {
        k: norm(counts[i])
        for k, i in zip(
            ("simple", "mid", "rich", "uniform"), (0, 4, 8, -1), strict=True
        )
    }
    arms.update(mix=norm(counts[:9].sum(0)), small=norm(small))
    if extra is not None:
        arms["oracle"] = norm(counts[9])
    return counts[:9], arms, (len(label), rules[subset], residual)


def grade(z, plan, key):
    label, y, _ = key
    before = h.decisions(z[0].sum(0))
    after = h.decisions(z)
    out = []
    for j, q in enumerate(plan):
        old = before[j]
        missing = z[q, y[q]].sum() == 0
        final = old if missing else after[j][q, y[q]]
        target = h.BITS[label] if j == 0 else label
        was = np.atleast_1d(old == target)
        hit = np.atleast_1d(final == target)
        out.append(
            [hit.mean(), (hit & ~was).mean(), (~hit & was).mean(), float(missing)]
        )
    return np.array(out)


def evaluate(arms, key):
    plans = {k: h.plan(z) for k, z in arms.items()}
    fixed = plans["mix"]
    plans["random"] = np.zeros(2, dtype=int)

    def score(k, z):
        v = grade(z, plans[k], key)
        return np.column_stack(
            [v[:, :3], grade(z, fixed, key)[:, 0], plans[k] != fixed, v[:, 3]]
        )

    return {k: score(k, z) for k, z in {**arms, "random": arms["mix"]}.items()}


def trial(rng, e):
    rows = []
    sizes_ = []
    for _ in range(16):
        fields, key = scene(rng, e)
        _, arms, (count, subset, _) = analyze(fields, e[1:])
        rows.append(evaluate(arms, key))
        sizes_.append([count, int(np.any(np.all(subset == key[2], axis=1)))])
    return {"arms": h.average(rows), "support": sizes_}


def study(seeds=SEEDS):
    def one(rng):
        return [trial(rng, e) for e in TEST]

    return [one(np.random.default_rng(s)) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
