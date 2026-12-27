"""OWLETNIGHTJAR. Batch occupancy under correlated direction evidence."""

import json
from math import asinh, erf, exp, fsum, sqrt

import rtm_repair_memodaydory_barnowl as b
from rtm_repair_memodaydory_barnowl import d


def probability(mu):
    r = asinh(0.75 * abs(mu) * exp(0.5))
    return 0.5 * erf(r / sqrt(2)) + 0.25 * (
        erf((r - 1) / sqrt(2)) + erf((r + 1) / sqrt(2))
    )


def pair(poly, rate):
    out = [0.0] * (len(poly) + 2)
    for i, u in enumerate(poly):
        out[i] += u * (1 - rate) ** 2
        out[i + 1] += u * 2 * rate * (1 - rate)
        out[i + 2] += u * rate**2
    return out


def q95(pmf):
    return next(i for i in range(len(pmf)) if fsum(pmf[: i + 1]) >= 0.95)


def distribution(policy, edit):
    dist = [0.0] * 17

    def go(path, p, v, poly):
        t = len(path)
        if t == 8:
            weight = sum(p) / d.SCALE**8
            for i, m in enumerate(poly):
                dist[i] += weight * m
            return
        s = -1 if edit and t == 2 else 1
        for y in d.Y:
            ask = policy[path, y * s] if policy else t + 1 in (4, 8)
            for z in d.Y if ask else (0,):
                nxt, good, _, q = d.branch(p, y, z)
                old, raw, _, u = d.branch(v, y * s, z * s)
                live = probability(2 * good / sum(q) - 1)
                if edit:
                    live = max(0.0, live - probability(2 * raw / sum(u) - 1))
                go(path + ((y * s, z * s),), nxt, old, pair(poly, live))

    go((), d.P, d.P, [1.0])
    assert abs(fsum(dist) - 1) < 1e-12
    dist = [v / fsum(dist) for v in dist]
    cdf = [fsum(dist[: i + 1]) ** 768 for i in range(17)]
    maximum = [u - v for u, v in zip(cdf, [0.0] + cdf[:-1], strict=True)]
    return {
        "pmf": dist,
        "q95": q95(dist),
        "mean": fsum(i * v for i, v in enumerate(dist)),
        "nonempty": 1 - dist[0],
        "max": maximum,
        "max_q95": q95(maximum),
    }


def study():
    policy = b.Stop((16, 8)).policy
    return {
        name: {"live": distribution(p, False), "revived": distribution(p, True)}
        for name, p in (("monitor", policy), ("periodic", None))
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
