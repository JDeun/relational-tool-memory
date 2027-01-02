"""BUNTING. Learn unlabelled tool reliabilities and hedge a prevalence shift."""

import json
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, lcm, prod

DEVICES = (
    (Q(1, 5), Q(3, 5), Q(4, 5)),
    (Q(4, 5), Q(4, 5), Q(3, 5)),
    (Q(2, 3), Q(3, 4), Q(5, 6)),
)
FEE = Q(1, 128)
ACTIONS = ("A", "B", "AA", "AB", "BA", "BB")


def probability(n, k, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def calibration(device):
    pi, u, v = device
    return [
        pi * probability(3, k, u) + (1 - pi) * probability(3, k, 1 - v)
        for k in range(4)
    ]


def training(devices, n):
    # Sorted tool counts are sufficient. Keep the multiplicity of each sort.
    groups = Counter(tuple(sorted(seq)) for seq in product(range(4), repeat=n))
    laws = [calibration(d) for d in devices]
    rows = {}
    for counts, copies in groups.items():
        weights = [
            Q(copies, len(devices)) * prod(law[k] for k in counts) for law in laws
        ]
        rows[counts] = weights
    if any(sum(col) != Q(1, len(devices)) for col in zip(*rows.values(), strict=True)):
        raise ArithmeticError("calibration mass mismatch")
    return rows


def joint(device, k, shift):
    pi, u, v = device
    if shift:
        pi = 1 - pi
    a = pi * probability(5, k, u)
    b = (1 - pi) * probability(5, k, 1 - v)
    return a * u, b * (1 - v), a * (1 - u), b * v


def values(weights, outcomes):
    # Do not plug in average parameters. Keep the full joint measure of
    # calibration, new count, hidden channel and optional extra report.
    row = tuple(
        sum(w * x for w, x in zip(weights, col, strict=True))
        for col in zip(*outcomes, strict=True)
    )
    mass = sum(row)
    result = []
    for action in ACTIONS:
        correct = row[int(action[0] == "B")] + row[2 + int(action[-1] == "B")]
        # Signals agree in two of four cases. Only conflicts can be probed.
        hit = (mass + correct) / 2
        requests = (len(action) == 2) * mass / 2
        result.append((hit, requests, hit - FEE * requests))
    return result


def tables(devices, n):
    calibration_rows = training(devices, n)
    result = []
    for shift in (False, True):
        by_count = [[joint(d, k, shift) for d in devices] for k in range(6)]
        options = [
            values(weights, outcomes)
            for weights in calibration_rows.values()
            for outcomes in by_count
        ]
        if sum(row[2][1] for row in options) != Q(1, 2):
            raise ArithmeticError("missing conflicts")
        result.append(options)
    return result


def integer_pairs(data):
    scale = lcm(*(v.denominator for side in data for row in side for _, _, v in row))
    pairs = [
        [(int(a[2] * scale), int(b[2] * scale)) for a, b in zip(x, y, strict=True)]
        for x, y in zip(*data, strict=True)
    ]
    return scale, pairs


def choose(row, p, direction=0):
    # Break ties by slope on the indicated side, then by action order.
    b = p.numerator
    a = p.denominator - b

    def key(i):
        x, y = row[i]
        return a * x + b * y, direction * (y - x)

    return max(range(len(row)), key=key)


def point(pairs, rule):
    return tuple(
        sum(row[i][j] for row, i in zip(pairs, rule, strict=True)) for j in (0, 1)
    )


def sweep(pairs):
    # Visit all within-row intersections. Each row contributes only changes
    # to the aggregate optimal line, not a new scan of all the other rows.
    events = defaultdict(lambda: [0, 0])
    x = y = 0
    for row in pairs:
        knots = set()
        for (i, j), (s, t) in combinations(row, 2):
            if i - s != j - t:
                p = Q(i - s, (i - s) - (j - t))
                if 0 < p < 1:
                    knots.add(p)
        a, b = row[choose(row, Q(0), 1)]
        x += a
        y += b
        for p in sorted(knots):
            c, d = row[choose(row, p, 1)]
            events[p][0] += c - a
            events[p][1] += d - b
            a, b = c, d
    best = tuple(sum(max(t[j] for t in row) for row in pairs) for j in (0, 1))
    if x != best[0]:
        raise ArithmeticError("left endpoint")
    risk = {Q(0): Q(0), Q(1): Q(0)}
    for p, (dx, dy) in sorted(events.items()):
        if (1 - p) * dx + p * dy != 0 or dy - dx < 0:
            raise ArithmeticError("inconsistent envelope change")
        x += dx
        y += dy
        risk[p] = (1 - p) * (best[0] - x) + p * (best[1] - y)
    if y != best[1]:
        raise ArithmeticError("right endpoint")
    value = max(risk.values())
    opt = [p for p, r in risk.items() if r == value]
    return best, value, (min(opt), max(opt)), len(risk)


def balance(pairs, best, value, p):
    left, right = [tuple(choose(row, p, sign) for row in pairs) for sign in (-1, 1)]

    def difference(rule):
        x, y = point(pairs, rule)
        a, b = best[0] - x, best[1] - y
        if (1 - p) * a + p * b != value:
            raise ArithmeticError("policy not optimal at stated prior")
        return a - b

    lo, hi = difference(left), difference(right)
    if not lo <= 0 <= hi:
        raise ArithmeticError("regrets do not bracket zero")
    if lo == 0 or hi == 0:
        return [(Q(1), left if lo == 0 else right)]
    t = Q(-lo, hi - lo)
    return [(1 - t, left), (t, right)]


def score(data, ceiling, support):
    if sum(w for w, _ in support) != 1 or min(w for w, _ in support) < 0:
        raise ValueError("invalid mixture")
    result = {"support": [(w, "".join(map(str, rule))) for w, rule in support]}
    for name, rows, top in zip(("same", "shift"), data, ceiling, strict=True):
        hit = requests = net = Q(0)
        for w, rule in support:
            for row, i in zip(rows, rule, strict=True):
                a, b, c = row[i]
                hit += w * a
                requests += w * b
                net += w * c
        if hit - requests * FEE != net or not 0 <= net <= top or requests > Q(1, 2):
            raise ArithmeticError("invalid integrated utility")
        result[name] = {
            "hit": hit,
            "requests": requests,
            "net": net,
            "regret": top - net,
        }
    result["worst"] = max(result["same"]["regret"], result["shift"]["regret"])
    return result


def solve(devices, n):
    data = tables(devices, n)
    scale, pairs = integer_pairs(data)
    best, value, interval, count = sweep(pairs)
    ceiling = tuple(Q(x, scale) for x in best)
    p = sum(interval) / 2
    support = balance(pairs, best, value, p)
    policies = {"mixed": score(data, ceiling, support)}
    for key, prior in (("same", Q(0)), ("half", Q(1, 2)), ("shift", Q(1))):
        rule = tuple(choose(row, prior) for row in pairs)
        policies[key] = score(data, ceiling, [(Q(1), rule)])
    majority = (1, 1, 1, 0, 0, 0) * (len(pairs) // 6)
    policies["majority"] = score(data, ceiling, [(Q(1), majority)])
    minimax = Q(value, scale)
    for name in ("same", "shift"):
        if policies["mixed"][name]["regret"] != minimax:
            raise ArithmeticError("primal and dual values differ")
    if min(v["worst"] for v in policies.values()) != minimax:
        raise ArithmeticError("a control beat the lower bound")
    return {
        "observations": len(pairs),
        "knots_including_endpoints": count,
        "least_favorable_interval": interval,
        "chosen_shift_prior": p,
        "oracle_net": ceiling,
        "minimax_regret": minimax,
        "policies": policies,
    }


if __name__ == "__main__":
    report = {
        "devices": DEVICES,
        "fee": FEE,
        "actions_by_digit": ACTIONS,
        "order": "Sorted training counts in lexical order, then new A count 0..5. A pair of letters gives choices following A and B.",
        "scope": "Risk averages over devices. The oracle knows the shift condition, not the device.",
        "cases": {n: solve(DEVICES, n) for n in (0, 1, 3)},
    }
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), default=str))
