"""Four gauge-invariant likelihood ratios suffice under a known prior."""

import json
from fractions import Fraction as Q
from math import prod
from random import Random

import rtm_repair_memodaydory_riverfalcon as f

SEEDS = range(50701001, 50701013)
TIMES = (3, 6, 12, 24, 48)


def weights(e):
    _a, p, y = e
    return tuple(Q(1, 8) + Q(3, 4) * (t if y else 1 - t) for t in p)


def full(log):
    w = [Q(1)] * 6
    for e in log:
        a = e[0]
        g = weights(e)
        w = [x * g[p[a]] for x, p in zip(w, f.P, strict=True)]
    return f.norm(w)


def vector(e):
    g = weights(e)
    return tuple(
        (g[j] / g[2]) ** (int(e[0] == i) - int(e[0] == 2))
        for i in (0, 1)
        for j in (0, 1)
    )


def step(state, e, direction=1):
    return tuple(u * v**direction for u, v in zip(state, vector(e), strict=True))


def decode(s):
    return f.norm(
        [
            prod((s[2 * i + j] for i, j in enumerate(p) if i < 2 and j < 2), start=Q(1))
            for p in f.P
        ]
    )


def size(values):
    return sum(x.numerator.bit_length() + x.denominator.bit_length() for x in values)


def speak(m, a, p):
    return sum(x * y for x, y in zip(m[a], p)) > Q(1, 2)


def trial(seed):
    rng = Random(seed)
    actual = rng.choice(f.P)
    log = []
    spoken = []
    state = (Q(1),) * 4
    result = []
    for n in range(1, 49):
        p = f.norm([Q(rng.randint(1, 9)) for _ in range(3)])
        a = rng.randrange(3)
        spoken.append(speak(f.marginal(decode(state)), a, p))
        y = int(rng.random() < float(p[actual[a]])) ^ int(rng.randrange(8) == 0)
        e = (a, p, y)
        log.append(e)
        state = step(state, e)
        if n not in TIMES:
            continue
        saved = tuple(zip(log, spoken, strict=True))
        base = full(log)
        assert f.invariant(base) == 1 and decode(state) == base
        changed = 0
        for i, old in enumerate(log):
            correction = (*old[:2], 1 - old[2])
            patched = step(step(state, old, -1), correction)
            expected = full(log[:i] + [correction] + log[i + 1 :])
            assert expected == decode(patched) and f.marginal(expected) == f.marginal(
                decode(patched)
            )
            undo = step(step(patched, correction, -1), old)
            again = step(step(undo, old, -1), correction)
            assert undo == state and again == patched
            assert tuple(zip(log, spoken, strict=True)) == saved
            changed += any(
                (u > Q(1, 2)) != (v > Q(1, 2))
                for r, s in zip(f.marginal(expected), f.marginal(base))
                for u, v in zip(r, s)
            )
        ratios = [t / base[-1] for t in base[:-1]]
        result.append(
            {"n": n, "four": size(state), "five": size(ratios), "changed": changed}
        )
    return result


if __name__ == "__main__":
    print(json.dumps([trial(s) for s in SEEDS], sort_keys=True))
