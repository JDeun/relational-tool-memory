"""Fixed, unobserved rates of change and the cost of erasing their dependence on direction."""

import json
from fractions import Fraction as Q
from itertools import product

PAIRS = ((10, 50), (20, 50), (10, 16))
D = 200


def run(s, r):
    a, b = 1, 1
    for x in s:
        a, b = (
            ((D - r) * a + r * b) * (1 if x else 9),
            ((D - r) * b + r * a) * (9 if x else 1),
        )
    return (a * (D - r), a * r, b * r, b * (D - r))


def mix(s, pair):
    a, b = (run(s, r) for r in pair)
    return tuple(x + y for x, y in zip(a, b, strict=True)), int(sum(b) > sum(a))


def pick(p):
    return p.index(max(p))


def trial(n, pair):
    mass = {}
    seen = {}
    hit = [0] * 3
    witness = None
    for x in product((0, 1), repeat=n):
        p, _ = mix(x, pair)
        j = pick(p)
        hit[0] += p[j]
        hit[1] += p[pick(run(x, sum(pair) // 2))]
        hit[2] += p[3 * x[-1]]
        key = (sum(x), x[-1])
        g = mass.setdefault(key, [0] * 4)
        for i, y in enumerate(p):
            g[i] += y
        if p.count(max(p)) == 1:
            if key in seen and seen[key][0] != j and witness is None:
                witness = [seen[key][1], x]
            seen[key] = j, x
    hit.append(sum(map(max, mass.values())))
    total = sum(sum(p) for p in mass.values())
    assert total == 4 * D * (10 * D) ** n
    assert max(hit) == hit[0] >= hit[3] >= hit[2]
    return {"example": witness, "hits": [str(Q(i, total)) for i in hit]}


def study():
    return [[trial(n, pair) for n in range(1, 13)] for pair in PAIRS]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
