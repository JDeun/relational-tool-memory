"""When a contextual exception and a redraw can be distinguished."""

import json
from fractions import Fraction as F

import numpy as np
from rtm_repair_memodaydory_rimeheron import Params, Tool

SEEDS = range(153401001, 153401005)
CASES = ((0, 0), (F(1, 4), 0), (0, F(3, 4)), (F(1, 2), 0), (0, 1), (F(3, 4), 0))
N = 65536


def pattern(eps, whole=False):
    a, b = F(3, 4), F(1, 4)
    if whole:
        return ((1 - eps) * (a * a + b * b) + eps * (b * b + a * a)) / 2
    return sum(((1 - eps) * p + eps * q) ** 2 for p, q in ((a, b), (b, a))) / 2


def moment(d):
    rates = (F(1, 10), F(9, 10))
    return sum(
        (1 - a) * (1 - b) * F(15, 32) ** 2 * (d if a != b else 1 - d) / 2
        for a in rates
        for b in rates
    )


def exact(e, h, d=F(1, 20)):
    v = (moment(d) - moment(1 - d)) ** 2
    return tuple((1 - 2 * e) ** 2 * (1 - h) ** j * v for j in (1, 2))


def trial(s, eps, h, n=N):
    rng = np.random.default_rng(s)
    order = rng.random(n) < 0.5
    marks = []
    for j in range(3):
        if j:
            order = np.where(rng.random(n) < float(h), rng.random(n) < 0.5, order)
        mode = rng.random(n) < 0.5
        actual = order ^ mode ^ (rng.random(n) < float(eps))
        d = np.where(actual[:, None], [0.05, 0.95], [0.95, 0.05])
        t = Tool(rng, (n, 2), Params(delta=d), 1)
        z = np.ones((n, 2), bool)
        for i in range(2):
            a, b = t.read(i)
            z &= a != b
        marks.append((z[:, 0].astype(int) - z[:, 1]) * np.where(mode, -1, 1))
    return [
        [int(x.sum()), int((x * x).sum())]
        for x in (marks[0] * marks[1], marks[0] * marks[2])
    ]


def study(seeds):
    out = []
    for j, (eps, h) in enumerate(CASES):
        expected = exact(eps, h)
        trials = [trial(s + 100 * j, eps, h) for s in seeds]
        n = N * len(seeds)
        for mu, points in zip(expected, zip(*trials)):
            count, squared = np.sum(points, axis=0)
            var = (squared - count**2 / n) / (n - 1)
            assert abs(count / n - float(mu)) < 5 * (var / n) ** 0.5
        out.append({"exact": list(map(str, expected)), "trials": trials})
    return {
        "cases": out,
        "example": list(
            map(str, (pattern(F(1, 4), True), pattern(F(1, 4)), pattern(F(1, 2))))
        ),
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
