"""MAGNOLIA. Fit competing source mechanisms and select a probe arm."""

import json
import math
import sys
from itertools import product
from pathlib import Path

STATES = tuple(product((-1, 1), repeat=2))
ARMS = tuple(product((0.75, 0.25), repeat=2))
CANDIDATES = tuple(product((-1, -0.5, 0, 0.5, 1), repeat=2))


def histogram(s):
    if set(s) - set("0123"):
        raise ValueError("invalid pair")
    return tuple(s.count(str(i)) for i in range(4))


def empirical(counts):
    n = sum(counts)
    mm, mp, pm, pp = counts
    if not n:
        raise ValueError("empty sample")
    return ((pm + pp - mm - mp) / n, (mp + pp - mm - pm) / n, (mm + pp - mp - pm) / n)


def prob(m):
    a, b, c = m
    return tuple((1 + r * a + t * b + r * t * c) * 0.25 for r, t in STATES)


def project(m):
    p = prob(m)
    if min(p) >= 0:
        return m
    s = 0.0
    for i, x in enumerate(sorted(p, reverse=True), 1):
        s += x
        if x > (s - 1) / i:
            threshold = (s - 1) / i
    return empirical(tuple(max(x - threshold, 0.0) for x in p))


def linear(source, arm):
    # E[D1]=l1*a+l2*b, E[D2]=r1*a+r2*b, E[D1 D2]=s*c+t.
    p, q = arm
    v, w = source
    return (
        p,
        (1 - p) * v,
        (1 - q) * w,
        q,
        p * q + (1 - p) * (1 - q) * v * w,
        p * (1 - q) * w + (1 - p) * q * v,
    )


def expected(m, basis):
    a, b, c = m
    x, y, u, v, s, t = basis
    return prob((x * a + y * b, u * a + v * b, s * c + t))


def fit(hist, source):
    terms = [linear(source, arm) for arm in ARMS]
    aa = ab = bb = at = bt = ss = st = 0.0
    for counts, basis in zip(hist, terms, strict=True):
        n = sum(counts)
        if not n:
            continue
        l, r, k = empirical(counts)
        x, y, u, v, s, t = basis
        aa += n * (x * x + u * u)
        bb += n * (y * y + v * v)
        ab += n * (x * y + u * v)
        at += n * (x * l + u * r)
        bt += n * (y * l + v * r)
        ss += n * s * s
        st += n * s * (k - t)
    det = aa * bb - ab * ab
    if det <= 0 or ss <= 0:
        raise ValueError("singular measured design")
    params = project(((at * bb - ab * bt) / det, (aa * bt - ab * at) / det, st / ss))
    probs = tuple(expected(params, t) for t in terms)
    ll = math.fsum(
        n * math.log(max(p, 1e-12))
        for counts, ps in zip(hist, probs, strict=True)
        for n, p in zip(counts, ps, strict=True)
        if n
    )
    return params, probs, ll


def mixture(hist):
    models = [fit(hist, h) for h in CANDIDATES]
    top = max(range(len(models)), key=lambda j: models[j][-1])
    best = models[top][-1]
    w = [math.exp(m[-1] - best) for m in models]
    denom = math.fsum(w)

    def average(seq):
        return math.fsum(t * v for t, v in zip(w, seq, strict=True)) / denom

    values = tuple(average(m[0][i] for m in models) for i in range(3))
    var = []
    for a in range(4):
        total = 0.0
        for z in range(4):
            outcomes = [m[1][a][z] for m in models]
            mu = average(outcomes)
            total += average((x - mu) ** 2 for x in outcomes)
        var.append(total)
    return {
        "source": CANDIDATES[top],
        "mix": values,
        "map": models[top][0],
        "high": empirical(hist[0]),
        "variance": var,
        "weights": [v / denom for v in w],
    }


def pilot(row):
    if len(row) != 64:
        raise ValueError("expected 64 pilot readings")
    return histogram(row[:32]), (0,) * 4, (0,) * 4, histogram(row[32:])


def select(rows):
    fits = [mixture(pilot(row)) for row in rows]
    return {
        "selected": [u["variance"].index(max(u["variance"])) for u in fits],
        "fits": fits,
        "candidates": CANDIDATES,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            select(json.loads(Path(sys.argv[1]).read_text())["observed"]),
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
