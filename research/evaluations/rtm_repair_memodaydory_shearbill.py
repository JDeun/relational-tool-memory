"""SHEARBILL. What can a controlled third input identify?"""

import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import prod

SIG = (-1, 1)
OBS = list(product(SIG, repeat=3))


def law(a, b, d, probe=False, common=F(0), aware=False, early=False, shared=F(0)):
    pmf = defaultdict(F)
    switches = SIG if probe else (1,)
    # Copies, independent errors, errors shared by three real executions.
    for mode, weight in (
        ("copy", d),
        ("own", (1 - d) * (1 - shared)),
        ("same", (1 - d) * shared),
    ):
        if not weight:
            continue
        for g, s, rev, h in product(SIG, switches, SIG, SIG):
            w = (
                weight
                * (1 + b * rev)
                / 2
                * (common if h == -1 else 1 - common)
                / (2 * len(switches))
            )
            if not w:
                continue
            for seq in OBS if mode == "own" else [(i,) for i in SIG]:
                z = w * prod((1 + a * e) / 2 for e in seq)
                if not z:
                    continue
                u, v, t = seq if len(seq) == 3 else seq * 3
                k = rev if early and mode == "copy" else 1
                last = s if aware or mode != "copy" else 1
                pmf[g, s, (g * h * u * rev, g * h * v * k, g * h * t * k * last)] += z
    assert sum(pmf.values()) == 1
    return pmf


def collapse(pmf):
    mass = defaultdict(F)
    mean = defaultdict(F)
    for (g, _, r), w in pmf.items():
        mass[r] += w
        mean[r] += w * g
    return dict(mass), {r: t / mass[r] for r, t in mean.items()}


def moments(plain, intervention):
    def avg(dist, f):
        return sum(w * f(g, s, *r) for (g, s, r), w in dist.items())

    m = avg(plain, lambda g, s, x, y, z: y * z)
    t = avg(plain, lambda g, s, x, y, z: x * y)
    assert t == avg(plain, lambda g, s, x, y, z: x * z)
    a = avg(intervention, lambda g, s, x, y, z: g * y)
    d = avg(intervention, lambda g, s, x, y, z: y * z)
    h = avg(intervention, lambda g, s, x, y, z: s * y * z)
    b = t / m if m else F(0)
    return a, b, m, d, h


def compressed(r, a, b, m):
    x, y, z = r
    den = 1 + m * (y * z + b * x * (y + z))
    return a * (b * x + y + z + b * m * x * y * z) / den if den else F(0)


def study():
    k = singular = cases = 0
    for a, b, d in product(
        [F(i, 4) for i in range(5)],
        [F(i, 2) for i in range(-2, 3)],
        [F(i, 4) for i in (0, 1, 3, 4)],
    ):
        raw = law(a, b, d)
        sample = law(a, b, d, True)
        u, v, m, t, h = moments(raw, sample)
        assert (u, t, h) == (a, d, (1 - d) * a * a) and m == d + h
        assert v == b or not m
        mass, mean = collapse(raw)
        for r, z in mean.items():
            assert compressed(r, u, v, m) == z
            x, y, w = r
            assert mass[r] == (1 + m * (y * w + b * x * (y + w))) / 8
            k += 1
        cases += 1
        singular += not m
    first = collapse(law(F(1, 2), F(-1, 2), F(0)))
    second = collapse(law(F(0), F(-1, 2), F(1, 4)))
    assert first[0] == second[0]
    return {
        "cases": cases,
        "singular": singular,
        "answers": k,
        "max_diff": str(max(abs(first[1][r] - second[1][r]) for r in OBS)),
        "contrast": [
            [list(r), str(first[0][r]), str(first[1][r]), str(second[1][r])]
            for r in OBS
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
