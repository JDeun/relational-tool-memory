"""One last intervention, on an unknown circuit, with a disjoint two-toggle query."""

import json
from functools import cache
from itertools import product

import numpy as np
import rtm_repair_memodaydory_shorerobin as s

SEEDS = range(55601001, 55601017)
TEST = ((4, 0.0, 0.05), (5, 0.25, 0.16), (5, 0.75, 0.08), (6, 1.0, 0.20))
BITS = np.asarray(list(product((0, 1), repeat=2)))
PROBES = 6


@cache
def library(n):
    x = np.arange(1 << n)
    v = (x[None, :] >> np.arange(n)[:, None]) & 1
    plain = []
    extra = []
    for i, j, k, u, w, b in s.hypotheses(n):
        slope = v[k] ^ b
        term = (v[i] ^ u) & (v[j] ^ w)
        plain.append(slope ^ term)
        for t in range(n):
            if t not in (i, j, k):
                for r in (0, 1):
                    extra.append(slope ^ (term & (v[t] ^ r)))
    return np.asarray(plain, dtype=np.int8), np.asarray(extra, dtype=np.int8)


def scene(rng, env):
    n, prob, e = env
    table = library(n)[int(rng.random() < prob)]
    rule = table[rng.integers(len(table))]
    x = int(rng.integers(1 << n))
    axes = rng.choice(n, 2, replace=False)
    targets = np.array([x, x ^ (1 << axes[0]), x ^ (1 << axes[1])])
    settings = rng.permutation(np.setdiff1d(np.arange(1 << n), targets))
    scan = settings[: 2 * n - 1]
    choices = settings[2 * n - 1 : 2 * n - 1 + PROBES]
    y = rule[scan] ^ (rng.random(len(scan)) < e)
    answer = int((rule[x] ^ rule[targets[1:]]) @ np.array([2, 1]))
    # Held-out actions are never part of the feature tuple.
    return (n, targets, scan, choices, y), (answer, rule[choices].copy(), e)


def basis(features, errors):
    n, targets, scan, choices, y = features
    out = []
    for table in library(n):
        code = (table[:, targets[:1]] ^ table[:, targets[1:]]) @ np.array([2, 1])
        diff = np.count_nonzero(table[:, scan] != y, axis=1)
        a = table[:, choices]
        kernel = np.concatenate([np.ones((len(table), 1)), a], axis=1)
        err = np.asarray(errors)[:, None]
        likelihood = err**diff * (1 - err) ** (len(scan) - diff) / len(table)
        mass = np.stack(
            [likelihood[:, code == i] @ kernel[code == i] for i in range(4)], axis=-1
        )
        mean = mass[:, :1, :]
        pos = err[:, :, None] * mean + (1 - 2 * err[:, :, None]) * mass[:, 1:, :]
        out.append(np.stack((mean - pos, pos), axis=2))
    return np.stack(out)


def mix(a, w):
    joint = (a * w[:, :, None, None, None]).sum((0, 1))
    return joint / joint.sum((1, 2), keepdims=True)


def direct(features, oracle=None):
    errors = [0.04, 0.12, 0.20, 0.125]
    if oracle is not None:
        errors.append(oracle[2])
    a = basis(features, errors)

    def est(p, sel):
        return mix(a[:, sel], np.array([1 - p, p])[:, None] * np.ones((1, len(sel))))

    arms = {
        "plain": est(0.0, [3]),
        "extra": est(1.0, [3]),
        "half": est(0.5, [3]),
        "mix": est(0.5, [0, 1, 2]),
    }
    if oracle is not None:
        arms["truth"] = est(oracle[1], [4])
    return arms


def utility(z):
    base = z.sum(axis=-1)
    q = z @ BITS
    return np.stack((np.maximum(q, base[..., None] - q).mean(-1), z.max(-1)))


def decisions(z):
    bits = (z @ BITS > z.sum(-1, keepdims=True) / 2 + 1e-13).astype(int)
    return bits, z.round(13).argmax(-1)


def plan(z):
    return utility(z).sum(2).round(12).argmax(1)


def grade(z, choice, key):
    label, true, e = key
    first = decisions(z[0].sum(0))
    final = decisions(z)
    result = []
    for j, k in enumerate(choice):
        p = e + (1 - 2 * e) * true[k]
        target = BITS[label] if j == 0 else label
        old = np.atleast_1d(first[j] == target)
        hit = (final[j][k] == target).reshape(2, -1)
        result.append(
            np.array([1 - p, p])
            @ np.column_stack([hit.mean(1), (hit & ~old).mean(1), (~hit & old).mean(1)])
        )
    return np.stack(result)


def assess(arms, key):
    plans = {k: plan(z) for k, z in arms.items()}
    fixed = plans["mix"]
    arms = {**arms, "random": arms["mix"]}
    plans["random"] = np.zeros(2, dtype=int)
    return {
        k: np.column_stack(
            (grade(z, plans[k], key), grade(z, fixed, key)[:, 0], plans[k] != fixed)
        )
        for k, z in arms.items()
    }


def average(rows):
    return {
        k: np.mean([t[k] for t in rows], axis=0).round(10).tolist() for k in rows[0]
    }


def study(seeds=SEEDS):
    def case(rng, env):
        data, key = scene(rng, env)
        return assess(direct(data, env), key)

    def trial(seed):
        rng = np.random.default_rng(seed)
        return [average([case(rng, env) for _ in range(32)]) for env in TEST]

    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
