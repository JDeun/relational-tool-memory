"""CURLEW. Exact minimax regret under a possible prevalence reversal."""

import json
from fractions import Fraction as Q
from itertools import combinations, pairwise, product
from math import comb, lcm, prod

DEVICES = (
    (Q(1, 4), Q(2, 3), Q(5, 6)),
    (Q(5, 6), Q(3, 4), Q(2, 3)),
    (Q(3, 5), Q(4, 5), Q(3, 5)),
)
FEE = Q(1, 128)
ACTIONS = ("A", "B", "AA", "AB", "BA", "BB")


def row(pi, u, v, k):
    # A and B are the latent channels, k counts reports in favor of A.
    a = pi * comb(5, k) * u**k * (1 - u) ** (5 - k)
    b = (1 - pi) * comb(5, k) * (1 - v) ** k * v ** (5 - k)
    after_a = (a * u, b * (1 - v))
    after_b = (a * (1 - u), b * v)
    values = []
    for action in ACTIONS:
        right = after_a[int(action[0] == "B")] + after_b[int(action[-1] == "B")]
        # Of four equally likely signals, two agree and are always correct.
        hit = (a + b + right) / 2
        requests = (a + b) / 2 if len(action) == 2 else Q(0)
        values.append((hit, requests, hit - requests * FEE))
    return values


def integer_pairs(same, shift):
    scale = lcm(
        *(
            net.denominator
            for t in (same, shift)
            for choices in t
            for _, _, net in choices
        )
    )
    pairs = [
        [(int(x[2] * scale), int(y[2] * scale)) for x, y in zip(a, b, strict=True)]
        for a, b in zip(same, shift, strict=True)
    ]
    return scale, pairs


def response(pairs, p):
    """Best action by count, using a shift probability p."""
    if not 0 <= p <= 1:
        raise ValueError("invalid probability")
    b = p.numerator
    a = p.denominator - b
    return tuple(
        max(range(len(options)), key=lambda i: a * options[i][0] + b * options[i][1])
        for options in pairs
    )


def point(pairs, rule):
    return tuple(sum(c[i][d] for c, i in zip(pairs, rule, strict=True)) for d in (0, 1))


def envelope(pairs, best):
    # The best response is separable by count. Its mean regret is concave
    # piecewise linear, with knots only at ties among actions of a single row.
    knots = {Q(0), Q(1)}
    for options in pairs:
        for (x, y), (u, v) in combinations(options, 2):
            if x - u != y - v:
                p = Q(x - u, (x - u) - (y - v))
                if 0 < p < 1:
                    knots.add(p)
    values = {}
    for p in sorted(knots):
        x, y = point(pairs, response(pairs, p))
        values[p] = (1 - p) * (best[0] - x) + p * (best[1] - y)
    value = max(values.values())
    opt = [p for p, loss in values.items() if loss == value]
    return value, (min(opt), max(opt)), len(knots)


def frontier(points):
    # Traverse nondominated points by increasing x. The upper boundary
    # has strictly decreasing slopes, ignoring redundant collinear points.
    efficient = []
    for x, y in sorted(points, reverse=True):
        if not efficient or y > efficient[-1][1]:
            efficient.append((x, y))
    hull = []
    for x, y in reversed(efficient):
        while len(hull) >= 2:
            (a, b), (c, d) = hull[-2:]
            if (c - a) * (y - d) < (d - b) * (x - c):
                break
            hull.pop()
        hull.append((x, y))
    return hull


def optimize(pairs):
    # All policy enumeration and convex hull orientation use integers.
    points = {}
    choices = [range(len(c)) for c in pairs]
    for rule in product(*choices):
        x = y = 0
        for options, i in zip(pairs, rule, strict=True):
            a, b = options[i]
            x += a
            y += b
        points.setdefault((x, y), rule)
    best = max(x for x, _ in points), max(y for _, y in points)

    def key(t):
        a, b = best[0] - t[0], best[1] - t[1]
        return max(a, b), a + b, points[t]

    single = min(points, key=key)
    upper = frontier(points)
    vertex = min(upper, key=key)
    loss = key(vertex)[0]
    support = [(Q(1), points[vertex])]
    # On each edge the maximum of the two linear regrets is minimized
    # at an endpoint or where the two regrets coincide.
    for left, right in pairwise(upper):
        a = (best[0] - left[0]) - (best[1] - left[1])
        b = (best[0] - right[0]) - (best[1] - right[1])
        if a > 0 > b:
            t = Q(a, a - b)
            value = best[0] - ((1 - t) * left[0] + t * right[0])
            if value < loss:
                loss = value
                support = [(1 - t, points[left]), (t, points[right])]
    dual, interval, knots = envelope(pairs, best)
    if dual != loss or loss > key(single)[0]:
        raise ArithmeticError("hull and independently optimized shift prior disagree")
    for p in interval:
        for _, rule in support:
            x, y = point(pairs, rule)
            if (1 - p) * (best[0] - x) + p * (best[1] - y) != dual:
                raise ArithmeticError("positive mixture component not a best response")
    return (
        {
            "rules": prod(map(len, choices)),
            "distinct_points": len(points),
            "vertices": len(upper),
            "knots": knots,
            "least_favorable_shift_interval": interval,
        },
        best,
        points[single],
        support,
        dual,
    )


def evaluate_rule(tables, best, support):
    if sum(w for w, _ in support) != 1 or min(w for w, _ in support) < 0:
        raise ValueError("invalid mixture")
    out = {"support": [(w, [ACTIONS[i] for i in rule]) for w, rule in support]}
    for s, table, ceiling in zip(("same", "shift"), tables, best, strict=True):
        hit = requests = net = Q(0)
        for weight, rule in support:
            for choices, action in zip(table, rule, strict=True):
                h, r, n = choices[action]
                hit += weight * h
                requests += weight * r
                net += weight * n
        if not (0 <= requests <= Q(1, 2) and 0 <= hit <= 1):
            raise ArithmeticError("invalid integrated rate")
        if hit - requests * FEE != net or net > ceiling:
            raise ArithmeticError("inconsistent policy value")
        out[s] = {
            "hit": hit,
            "requests": requests,
            "net": net,
            "regret": ceiling - net,
        }
    out["worst"] = max(out["same"]["regret"], out["shift"]["regret"])
    return out


def solve(pi, u, v):
    tables = [[row(p, u, v, k) for k in range(6)] for p in (pi, 1 - pi)]
    scale, pairs = integer_pairs(*tables)
    counts, best, single, support, dual = optimize(pairs)
    ceiling = tuple(Q(n, scale) for n in best)
    rules = {
        "same": response(pairs, Q(0)),
        "reversed": response(pairs, Q(1)),
        "half": response(pairs, Q(1, 2)),
        "majority": (1, 1, 1, 0, 0, 0),
        "single": single,
    }
    policies = {
        name: evaluate_rule(tables, ceiling, [(Q(1), rule)])
        for name, rule in rules.items()
    }
    policies["mixed"] = evaluate_rule(tables, ceiling, support)
    if policies["mixed"]["worst"] != Q(dual, scale):
        raise ArithmeticError("policy accounting disagrees with minimax value")
    return {
        "device": (pi, u, v),
        "audit": counts,
        "best_net": ceiling,
        "dual_regret": Q(dual, scale),
        "policies": policies,
        "gain_over_single": policies["single"]["worst"] - policies["mixed"]["worst"],
    }


if __name__ == "__main__":
    report = {
        "cases": [solve(*d) for d in DEVICES],
        "fee": FEE,
        "order": "Same, reversed. Actions in ascending A count; two letters choose after A or B.",
        "ties": "Immediate before recheck, A before B. Among deterministic minimax ties, minimize summed regret then lexicographic action indices.",
    }
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), default=str))
