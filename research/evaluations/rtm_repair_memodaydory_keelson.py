"""KEELSON. Value of transferring a propensity under an uncertain regime shift."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_skiff as sk
import rtm_repair_memodaydory_windward as w

INPUTS = tuple(product(range(1, 16, 2), repeat=2))
HALF = Q(1, 2)
SHIFTS = tuple(Q(i, 4) for i in range(5))
SIZES = (12, 48)


def update(n):
    """Likelihood of each training count, posterior mean and clipped inverse."""
    counts = []
    for p in sk.GRID:
        q = sk.mismatch(p, 3)
        raw = sk.binomial(q, n)
        den = q.denominator**n
        if sum(raw) != den:
            raise ArithmeticError("Training law")
        counts.append([Q(x, den) for x in raw])
    for j, weights in enumerate(zip(*counts, strict=True)):
        post = sum(p * v for p, v in zip(sk.GRID, weights, strict=True)) / sum(weights)
        inverse = min(Q(1), max(Q(0), Q(11 * n - 16 * j, 6 * n)))
        yield weights, post, inverse


def shift(p, s):
    return p * (1 - s) + (1 - p) * s


def estimates(post, inverse):
    return {
        "neutral": HALF,
        "inverse": inverse,
        "posterior": post,
        **{f"shift{s}": shift(post, s) for s in SHIFTS[1:]},
    }


def rewards(rows, a, b):
    """Each endpoint is P(history) times E[net | history,F], scaled by BASE*256."""
    odd = a * (16 - b) + (16 - a) * b
    positive = (odd, odd + a * b, 256 - odd, 256 - odd + (16 - a) * b)
    values = w.dots(rows, positive)
    replies = [(256 * sum(row) - v, v) for row, v in zip(rows, values, strict=True)]
    cost = sum(rows[0]) * 8
    return (
        *replies[0],
        *(
            x + y - cost
            for k in (1, 3, 5)
            for x, y in product(replies[k], replies[k + 1])
        ),
    )


def add_curve(left, right, mass, grid, changes):
    """Accumulate the active plan at each sorted propensity via range differences.

    For two endpoints with the same first maximizer, every earlier line is
    strictly below it at both ends and every later line weakly below. Thus no
    crossing, including an isolated tie, can change the plan in between.
    """

    def select(i):
        num, den = grid[i]
        best = 0
        best_score = left[0] * (den - num) + right[0] * num
        for j in range(1, len(left)):
            score = left[j] * (den - num) + right[j] * num
            if score > best_score:
                best, best_score = j, score
        return best

    def change(i, old, new):
        changes[i][0] += left[new] - left[old]
        changes[i][1] += right[new] - right[old]
        changes[i][2] += mass * ((new >= 2) - (old >= 2))

    def visit(i, j, first, last):
        if first == last:
            return
        if j - i == 1:
            change(j, first, last)
            return
        mid = (i + j) // 2
        plan = select(mid)
        visit(i, mid, first, plan)
        visit(mid, j, plan, last)

    first = select(0)
    changes[0][0] += left[first]
    changes[0][1] += right[first]
    changes[0][2] += mass * (first >= 2)
    visit(0, len(grid) - 1, first, select(len(grid) - 1))


def values(points):
    grid = [(x.numerator, x.denominator) for x in points]
    changes = [[0, 0, 0] for x in points]
    total = 0
    for history in product(((0, 0), (0, 1), (1, 0), (1, 1)), repeat=4):
        left = w.channels(history, 0)[0]
        right = w.channels(history, 4)[0]
        mass = sum(left[0])
        if mass != sum(right[0]):
            raise ArithmeticError("Ordinary data must not identify F")
        total += mass
        for a, b in INPUTS:
            add_curve(rewards(left, a, b), rewards(right, a, b), mass, grid, changes)
    if total != w.BASE:
        raise ArithmeticError("History law")
    unit = total * len(INPUTS)
    left = right = checks = 0
    curve = {}
    previous = None
    for p, (x, y, c) in zip(points, changes, strict=True):
        left += x
        right += y
        checks += c
        # Slopes of a maximum of affine functions must be nondecreasing.
        if previous is not None and previous > right - left:
            raise ArithmeticError("Convexity")
        if not 0 <= checks <= unit:
            raise ArithmeticError("Check rate")
        previous = right - left
        curve[p] = (Q(left, 256 * unit), Q(right, 256 * unit), Q(checks, unit))
    return curve


def score(curve, pred, true):
    lo, hi, rate = curve[pred]
    return lo * (1 - true) + hi * true, rate


def cross(same, flipped, neutral, neutral_flipped=None):
    """Shift where interpolated net utility matches the neutral policy."""
    if neutral_flipped is None:
        neutral_flipped = neutral
    flipped = flipped - neutral_flipped + neutral
    if same == flipped:
        return "all" if same == neutral else None
    root = (same - neutral) / (same - flipped)
    return root if 0 <= root <= 1 else None


def report(n, data, curve):
    policies = tuple(estimates(HALF, HALF))
    rows = []
    for i, p in enumerate(sk.GRID):
        result = {}
        for key in policies:
            x = y = checks = Q(0)
            for weights, post, inverse in data:
                wgt = weights[i]
                pred = estimates(post, inverse)[key]
                same, rate = score(curve, pred, p)
                flip, _ = score(curve, pred, 1 - p)
                x += wgt * same
                y += wgt * flip
                checks += wgt * rate
            result[key] = (x, y, checks)
        oracle, rate = score(curve, p, p)
        flipped, rev_rate = score(curve, 1 - p, 1 - p)
        if any(x > oracle or y > flipped for x, y, _ in result.values()):
            raise ArithmeticError("Oracle bound")
        rows.append(
            {
                "p": p,
                "sameFlipCheck": result,
                "breakEven": {
                    k: cross(*result[k][:2], *result["neutral"][:2])
                    for k in ("posterior", "inverse")
                },
                "oracleSameFlip": (oracle, flipped),
                "oracleCheckSameFlip": (rate, rev_rate),
            }
        )

    avg = {
        key: tuple(
            sum(row["sameFlipCheck"][key][j] for row in rows) / 3 for j in range(3)
        )
        for key in policies
    }
    if avg["neutral"][0] != avg["neutral"][1] or avg["neutral"] != avg["shift1/2"]:
        raise ArithmeticError("Neutral law")
    neutral = avg["neutral"][0]
    threshold = {key: cross(*avg[key][:2], neutral) for key in ("posterior", "inverse")}
    oracle = sum(row["oracleSameFlip"][0] for row in rows) / 3
    oracle_rate = sum(row["oracleCheckSameFlip"][0] for row in rows) / 3
    cases = []
    for s in SHIFTS:
        key = f"shift{s}" if s else "posterior"
        net = {k: (1 - s) * x + s * y for k, (x, y, _) in avg.items()}
        if not max(net.values()) == net[key] <= oracle:
            raise ArithmeticError("Bayes predictive ranking")
        cases.append(
            {
                "shift": s,
                "neutral": neutral,
                "inverse": net["inverse"],
                "posterior": net["posterior"],
                "predictive": net[key],
                "predictiveCheck": avg[key][2],
                "oracle": oracle,
            }
        )
    return {
        "n": n,
        "contexts": rows,
        "averageSameFlipCheck": avg,
        "breakEven": threshold,
        "oracleCheck": oracle_rate,
        "shifts": cases,
    }


def run():
    weights = {n: list(update(n)) for n in SIZES}
    points = set(sk.GRID)
    for data in weights.values():
        for _, post, inverse in data:
            points.update(estimates(post, inverse).values())
    curve = values(sorted(points))
    return {
        "experiment": "KEELSON",
        "histories": 256,
        "grid": len(INPUTS),
        "queries": len(curve),
        "clip": [0, 1],
        "units": "Net hit probability after charging 1/32 per check. Accuracy = net + check/32.",
        "rows": [report(n, weights[n], curve) for n in SIZES],
    }


if __name__ == "__main__":
    print(json.dumps(run(), default=str, sort_keys=True, separators=(",", ":")))
