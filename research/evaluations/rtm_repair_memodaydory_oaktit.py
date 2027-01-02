"""Minimal observation states for action, abstention and selective follow-up."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_snowgrebe as t

LAWS = ((5, 13, 12, 11), (13, 6, 12, 14), (0, 12, 12, 12), (16, 12, 12, 12))
SIGNS = (-1, 1)
TESTS = "QIRqir"
HIDDEN = tuple(product(range(3), SIGNS))
ACTIONS = tuple(product(range(6), range(2)))


def bits(j):
    return tuple(2 * ((j >> i) & 1) - 1 for i in range(6))


def put(j, i, b):
    return (j & ~(1 << i)) | (b << i)


def mean(k, i):
    return 2 * t.bit(k, i) - 1


def mass(law, j):
    out = []
    for k, h in HIDDEN:
        m = 16 + h * law[0]
        for i, r in enumerate(bits(j)):
            m *= 16 + r * h * mean(k, i // 2) * law[1 + i // 2]
        out.append(m)
    return tuple(out)


def measure(weights, law, a, out):
    i = a % 3
    return tuple(
        p * (256 + out * (16 * h if a < 3 else law[0]) * mean(k, i) * law[1 + i])
        for p, (k, h) in zip(weights, HIDDEN)
    )


def now(w, q):
    yes = w[2 * q] + w[2 * q + 1]
    no = sum(w) - yes
    if 4 * min(no, yes) >= sum(w):
        return sum(w) * 25, "hold"
    return min(no, yes) * 100, "yes" if yes > no else "no"


@cache
def policy(law, w, q):
    price, act = now(w, q)
    best = 512 * price
    for a in range(6):
        after = sum(now(measure(w, law, a, d), q)[0] for d in SIGNS)
        cost = (1 + a % 3 + a // 3) * sum(w) * 512 + after
        if cost < best:
            best, act = cost, TESTS[a]
    return act, best


def classify(law, j):
    w = mass(law, j)
    yes = tuple(2 * sum(w[2 * q : 2 * q + 2]) > sum(w) for q in range(3))
    acts = tuple(policy(law, w, q)[0] for q in range(3))
    return {
        "first": yes[0],
        "hold": now(w, 0)[1],
        "three": yes,
        "ask": acts[0],
        "all": acts,
        "posterior": tuple(Q(a, sum(w)) for a in w),
    }


def count(rows, key):
    values = [e[key] for e in rows]
    direct = len(set(values))
    once = len(
        {
            (values[i], tuple(values[put(i, j, b)] for j, b in ACTIONS))
            for i in range(64)
        }
    )
    # Refine until the partition is closed under arbitrary future overwrites.
    labels = [values.index(v) for v in values]
    while True:
        f = [
            (labels[i], tuple(labels[put(i, j, b)] for j, b in ACTIONS))
            for i in range(64)
        ]
        nxt = [f.index(v) for v in f]
        if nxt == labels:
            break
        labels = nxt
    return [direct, once, len(set(labels))]


def study():
    data = []
    for law in LAWS:
        rows = [classify(law, i) for i in range(64)]
        assert sum(sum(mass(law, i)) for i in range(64)) == 3 * 32**7
        counts = {key: count(rows, key) for key in rows[0]}
        assert counts["posterior"][0] <= 27
        total = 3 * 32**7
        chosen = {
            a: sum(sum(mass(law, i)) for i, e in enumerate(rows) if e["ask"] == a)
            for a in list(TESTS) + ["yes", "no", "hold"]
        }
        now_cost = sum(now(mass(law, i), 0)[0] for i in range(64))
        next_cost = sum(policy(law, mass(law, i), 0)[1] for i in range(64))
        assert next_cost <= 512 * now_cost
        data.append(
            {
                "count": counts,
                "choices": {k: str(Q(v, total)) for k, v in chosen.items()},
                "before": str(Q(now_cost, 100 * total)),
                "after": str(Q(next_cost, 51200 * total)),
            }
        )
    return data


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
