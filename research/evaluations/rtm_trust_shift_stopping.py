"""R1444. Exact stopping under symmetric persistence, no tool responses."""

import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import pairwise
from math import comb

H = 8
RATES = tuple(F(i, 8) for i in (1, 3, 5, 7))
NOISE = (F(1, 20), F(1, 5), F(7, 20))
COSTS = (F(0), F(1, 2000), F(1, 1000), F(1, 500), F(1, 200))


def report_prob(r, e):
    return e + (1 - 2 * e) * r


def likelihood(r, e, n, k):
    p = report_prob(r, e)
    return p**k * (1 - p) ** (n - k)


def history(e, k):
    if k is None:
        return F(1), [F(1, 4)] * 4, F(1, 2)
    w = [comb(H, k) * likelihood(r, e, H, k) / 4 for r in RATES]
    mass = sum(w)
    old = sum(a * r for a, r in zip(w, RATES, strict=True)) / mass
    post = [(a + b) / (2 * mass) for a, b in zip(w, reversed(w), strict=True)]
    assert sum(post) == 1 and sum(r * z for r, z in zip(RATES, post, strict=True)) == F(
        1, 2
    )
    return mass, post, old


def solve(prior, e, cost):
    # Backward induction uses predictive probabilities conditional on observed counts.
    stop = {}
    avg = {}
    values = {}
    fixed = [F(0)] * (H + 1)
    for n in range(H, -1, -1):
        for k in range(n + 1):
            w = [z * likelihood(r, e, n, k) for r, z in zip(RATES, prior, strict=True)]
            p = sum(a * r for a, r in zip(w, RATES, strict=True)) / sum(w)
            avg[n, k] = p
            loss = p * (1 - p)
            fixed[n] += comb(n, k) * sum(w) * (loss + cost * n)
            go = None
            if n < H:
                q = report_prob(p, e)
                go = cost + q * values[n + 1, k + 1] + (1 - q) * values[n + 1, k]
            stop[n, k] = go is None or loss <= go
            values[n, k] = loss if stop[n, k] else go
    # Independent forward computation conditional on the true rate. Includes noise
    # in the checks and irreducible uncertainty of a distinct, unseen request.
    ended = [F(0)] * (H + 1)
    brier = F(0)
    decisions = defaultdict(set)
    for r, z in zip(RATES, prior, strict=True):
        step = report_prob(r, e)
        live = {0: z}
        for n in range(H + 1):
            nxt = defaultdict(F)
            for k, mass in live.items():
                decisions[n].add((k, stop[n, k]))
                if stop[n, k]:
                    ended[n] += mass
                    p = avg[n, k]
                    brier += mass * (r * (1 - p) ** 2 + (1 - r) * p**2)
                else:
                    nxt[k] += mass * (1 - step)
                    nxt[k + 1] += mass * step
            live = nxt
        assert not live
    count = sum(n * a for n, a in enumerate(ended))
    assert sum(ended) == 1 and brier + count * cost == values[0, 0] <= min(fixed)
    assert cost > 0 or fixed[-1] == values[0, 0]
    return values[0, 0], brier, count, ended, fixed, decisions


def case(e, c):
    total = risk = checks = old = F(0)
    fixed = [F(0)] * (H + 1)
    hist = [F(0)] * (H + 1)
    actions = defaultdict(dict)
    mass = F(0)
    for k in range(H + 1):
        prob, prior, previous = history(e, k)
        mass += prob
        loss, brier, count, ending, options, decisions = solve(prior, e, c)
        total += prob * loss
        risk += prob * brier
        old += prob * (F(1, 4) + (previous - F(1, 2)) ** 2)
        checks += prob * count
        for j in range(H + 1):
            fixed[j] += prob * options[j]
            hist[j] += prob * ending[j]
        for n, items in decisions.items():
            for pos, stop in items:
                actions[n][k, pos] = stop
    assert mass == 1 and total == risk + checks * c and sum(hist) == 1
    blind = solve(history(e, None)[1], e, c)
    assert total <= min(min(fixed), blind[0]) and fixed[0] == F(1, 4)
    # Only reachable states count. Require a change with either variable held fixed.
    switch = []
    for n, d in actions.items():
        if len(set(d.values())) == 2:
            old_sensitive = any(
                len({v for (_, b), v in d.items() if b == p}) == 2 for p in range(n + 1)
            )
            new_sensitive = any(
                len({v for (a, _), v in d.items() if a == p}) == 2 for p in range(H + 1)
            )
            if old_sensitive and new_sensitive:
                switch.append(n)
    return {
        "error": float(e),
        "cost": float(c),
        "total": float(total),
        "exact": str(total),
        "brier": float(risk),
        "checks": float(checks),
        "stopMass": list(map(float, hist)),
        "fixed": list(map(float, fixed)),
        "bestCount": fixed.index(min(fixed)),
        "blind": float(blind[0]),
        "blindChecks": float(blind[2]),
        "copyPast": float(old),
        "gains": {
            "bestFixed": float(min(fixed) - total),
            "blind": float(blind[0] - total),
            "all": float(fixed[-1] - total),
        },
        "switch": sorted(switch),
        "reachable": {
            str(n): [[a, b, "stop" if d[a, b] else "check"] for a, b in sorted(d)]
            for n, d in actions.items()
        },
        "pass": bool(total < min(min(fixed), blind[0]) and switch),
    }


def report():
    rows = [case(e, c) for e in NOISE for c in COSTS]
    assert all(
        a["checks"] >= b["checks"]
        for a, b in pairwise(rows)
        if a["error"] == b["error"]
    )
    main = next(r for r in rows if r["error"] == 0.2 and r["cost"] == 0.001)
    return {
        "run": 1444,
        "targets": 0,
        "conditions": rows,
        "main": [0.2, 0.001],
        "pass": main["pass"],
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
