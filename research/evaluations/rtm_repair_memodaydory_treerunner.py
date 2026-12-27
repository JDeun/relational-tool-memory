"""TREERUNNER. Achieved state versus requested operation."""

import json
from collections import defaultdict
from fractions import Fraction as F


def grid(n):
    return [
        (F(i, n), F(j, n), F(n - i - j, n))
        for i in range(n + 1)
        for j in range(n + 1 - i)
    ]


def achieved(pos, neg):
    return (*pos, 0, neg[0] + neg[1], neg[2])


def invert(m):
    k = 2 * m[0]
    return k, m[1] - k / 2, m[2]


def study(n=8):
    params = grid(n)
    full = defaultdict(set)
    joint = defaultdict(set)
    marginal = defaultdict(set)
    for p in params:
        for q in params:
            obs = achieved(p, q)
            mix = tuple((a + b) / 2 for a, b in zip(obs[:3], obs[3:], strict=True))
            target = (p[1] + q[1]) / 2
            if p == q:
                assert invert(mix) == p
                full[mix].add(p)
            joint[obs].add(target)
            marginal[mix].add(target)

    def limits(cells):
        width = max(max(v) - min(v) for v in cells.values())
        key = next(k for k, v in cells.items() if max(v) - min(v) == width)
        return {
            "groups": len(cells),
            "ambiguous": sum(len(v) > 1 for v in cells.values()),
            "width": width,
            "example": key,
            "values": sorted(cells[key]),
        }

    assert all(
        v == {k[1] / 2 + (k[4] - F(i, n)) / 2 for i in range(int(n * k[4]) + 1)}
        for k, v in joint.items()
    )
    return {
        "states": len(params),
        "pairs": len(params) ** 2,
        "independent": len(full),
        "joint": limits(joint),
        "marginal": limits(marginal),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
