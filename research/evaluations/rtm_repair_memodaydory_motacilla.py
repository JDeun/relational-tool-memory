"""MOTACILLA. Sparse correction using relative weights and a common total."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product

from rtm_repair_memodaydory_honker import best, direct, mass, merged, pair

P = Q(5, 8)
D = Q(1, 4)


def weight(count, p=P, d=D):
    a = (1 - p) / 7
    odds = p / a
    if count < 3:
        return odds**count
    h = d / ((1 - d) * a * a)
    return (odds**3 + h * odds) / (1 + h)


def build(z):
    x = [weight(z.count(i)) for i in range(8)]
    pairs = tuple(pair(x[i], x[i + 1]) for i in range(0, 8, 2))
    return pairs, sum(x)


def change(state, z, new):
    pairs, total = state
    updates = list(pairs)
    if z[0] == new:
        return state, 0
    for i, amount in ((z[0], -1), (new, 1)):
        m, s = updates[i // 2]
        n = z.count(i)
        diff = weight(n + amount) - weight(n)
        updates[i // 2] = m + diff, s + diff * (1 - 2 * (i % 2))
        total += diff
    return (tuple(updates), total), len({z[0] // 2, new // 2})


def normalize(state):
    pairs, total = state
    return tuple((m + q * s) / (2 * total) for m, s in pairs for q in (1, -1))


def decide(state):
    return best(merged(state[0]), range(12))


def study():
    dist = Counter()
    changes = irreversible = 0
    weighted = Q(0)
    for z in product(range(8), repeat=3):
        base = build(z)
        raw = mass(z, P, D)
        original = decide(base)
        assert original == best(direct(raw), range(12))
        for i in range(8):
            next_z = (i, *z[1:])
            step, n = change(base, z, i)
            dist[n] += 1
            assert step == build(next_z)
            w = mass(next_z, P, D)
            assert normalize(step) == tuple(v / sum(w) for v in w)
            after = decide(step)
            assert after == best(direct(w), range(12))
            undo, _ = change(step, next_z, z[0])
            assert undo == base and change(undo, z, i)[0] == step
            if original != after:
                changes += 1
                weighted += sum(raw) / 64
                # Any original bit is compatible with either result at a distinct
                # address because every conditional error probability is positive.
                irreversible += 1
    return {
        "states": sum(dist.values()),
        "updates": dict(dist),
        "changed": changes,
        "unrecoverable": irreversible,
        "action_change_probability": weighted,
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
