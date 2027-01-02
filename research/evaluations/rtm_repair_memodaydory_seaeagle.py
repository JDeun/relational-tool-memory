"""Online joint masses vs delayed hazards, tested on every short stream."""

import json
from fractions import Fraction as Q
from itertools import product


def prob(a, b, k, r):
    return r if a == b else (1 - r) / (k - 1)


def enumerate_all(tags, c, r, k=3):
    w = [[Q(0)] * len(tags) for _ in range(k)]
    total = 0
    for path in product(range(k), repeat=len(tags)):
        score = Q(1, k)
        last = {}
        for i, (z, x) in enumerate(zip(path, tags, strict=True)):
            if i:
                score *= prob(z, path[i - 1], k, c)
            score *= prob(z, x, k, r)
            last[z] = i
        total += score
        for j, t in last.items():
            w[j][t] += score
    return [[a / total for a in row] for row in w] if total else None


def hazard(w):
    total = Q(1)
    out = []
    for x in reversed(w):
        out.append(x / total if total else Q(0))
        total -= x
    assert total >= 0
    return out[::-1]


def decode(h):
    suffix = Q(1)
    out = []
    for rate in h[::-1]:
        out.append(suffix * rate)
        suffix *= 1 - rate
    return out[::-1]


def stream(tags, c, r, k=3):
    # p[z] and joint[z,j,t] carry mass on latent z and last write t to j.
    p = [Q(1, k)] * k
    joint = [[[] for _ in range(k)] for _ in range(k)]
    marg = [[] for _ in range(k)]
    for i, label in enumerate(tags):
        matrix = [
            [prob(prev, z, k, c) * prob(z, label, k, r) for prev in range(k)]
            for z in range(k)
        ]
        updated = [sum(u * v for u, v in zip(row, p, strict=True)) for row in matrix]
        total = sum(updated)
        if not total:
            return None
        p = [u / total for u in updated]
        nxt = []
        for z in range(k):
            marg[z].append(p[z])
            rows = []
            for j in range(k):
                if z == j:
                    rows.append([Q(0)] * i + [p[z]])
                else:
                    rows.append(
                        [
                            sum(matrix[z][v] * joint[v][j][t] for v in range(k)) / total
                            for t in range(i)
                        ]
                        + [Q(0)]
                    )
            nxt.append(rows)
        joint = nxt
    return [
        [sum(joint[v][j][i] for v in range(k)) for i in range(len(tags))]
        for j in range(k)
    ], marg


def study():
    rows = []
    for c, r in product((Q(0), Q(1, 3), Q(3, 4)), (Q(1, 3), Q(2, 3), Q(1))):
        impossible = diff = flips = 0
        for tags in product(range(3), repeat=4):
            gold = enumerate_all(tags, c, r)
            actual = stream(tags, c, r)
            if gold is None:
                assert actual is None
                impossible += 1
                continue
            assert actual[0] == gold
            for w, m in zip(gold, actual[1], strict=True):
                assert decode(hazard(w)) == w
                approx = decode(m)
                for z in product((-1, 1), repeat=4):
                    a = sum(v * y for v, y in zip(w, z, strict=True))
                    b = sum(v * y for v, y in zip(approx, z, strict=True))
                    diff += int(a != b)
                    flips += int((a > 0) != (b > 0))
        rows.append(
            {
                "c": str(c),
                "r": str(r),
                "impossible": impossible,
                "total": (81 - impossible) * 48,
                "diff": diff,
                "flips": flips,
            }
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
