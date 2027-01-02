"""ASTROLABE. Exact decision intervals when the propensity of a real change varies."""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise, product

from rtm_repair_memodaydory_windward import BASE, channels

# In order of precedence, each plan is an action followed by its contingent replies.
PLANS = [(0, 0), (0, 1)] + list(product((1, 2, 3), (0, 1), (0, 1)))
GRID = tuple(product(range(1, 16, 2), repeat=2))


def branch_hits(rows, a, b):
    """Counts of correct replies 0 and 1 in each branch, scaled by 16**2."""
    odd = 16 * (a + b) - 2 * a * b
    positive = (odd, odd + a * b, 256 - odd, 256 - odd + (16 - a) * b)
    answers = []
    for row in rows:
        ones = sum(x * y for x, y in zip(row, positive, strict=True))
        answers.append((256 * sum(row) - ones, ones))
    return answers


def scores(hits):
    cost = sum(hits[0]) // 32
    return (
        *hits[0],
        *(hits[2 * k - 1][x] + hits[2 * k][y] - cost for k, x, y in PLANS[2:]),
    )


def feasible(lines):
    """Intersect the pairwise winning half intervals for each affine plan.

    Each line is given by its values at zero and one. Singleton intervals and
    duplicates are retained so the priority winner is defined at every tie.
    """
    intervals = {}
    for i, (x, y) in enumerate(lines):
        low, high = (0, 1), (1, 1)
        for u, v in lines:
            if x < u:
                if y < v:
                    break
                n, d = u - x, (u - x) + (y - v)
                if n * low[1] > d * low[0]:
                    low = n, d
            elif y < v:
                n, d = x - u, (x - u) + (v - y)
                if n * high[1] < d * high[0]:
                    high = n, d
        else:
            if low[0] * high[1] <= high[0] * low[1]:
                intervals[i] = Fraction(*low), Fraction(*high)
    return intervals


def regions(lines):
    """Alternate exact boundary decisions with constant open-interval decisions."""
    spans = feasible(lines)
    knots = sorted({t for bounds in spans.values() for t in bounds})
    if knots[0] != 0 or knots[-1] != 1:
        raise ArithmeticError("Missing endpoint")
    probes = [knots[0]]
    for x, y in pairwise(knots):
        probes.extend(((x + y) / 2, y))
    result = []
    for p in probes:
        winners = tuple(i for i, (lo, hi) in spans.items() if lo <= p <= hi)
        n, d = p.numerator, p.denominator
        values = [x * (d - n) + y * n for x, y in lines]
        optimum = max(values)
        if winners != tuple(i for i, v in enumerate(values) if v == optimum):
            raise ArithmeticError("Envelope disagrees with all-plan enumeration")
        result.append((p, winners))
    return result


def check_direct(left, right, p, winner):
    """Mix audit masses *before* deciding, maximizing each branch independently."""
    n, d = p.numerator, p.denominator
    hits = [
        ((d - n) * x + n * u, (d - n) * y + n * v)
        for (x, y), (u, v) in zip(left, right, strict=True)
    ]
    fee = sum(hits[0]) // 32
    gains = [max(hits[0])] + [max(hits[i]) + max(hits[i + 1]) - fee for i in (1, 3, 5)]
    k = gains.index(max(gains))
    selected = hits[2 * k - 1 : 2 * k + 1] if k else hits[:1]
    policy = (k, *(int(one > zero) for zero, one in selected))
    if PLANS[winner] != policy:
        raise ArithmeticError("Branchwise optimum disagrees with plan index")


def endpoint_loss(lines, first, last):
    """Largest regret of taking the better of the two endpoint plans.

    On each side of their crossing, regret is convex and hence maximized
    at an endpoint. At the two outer endpoints it is zero by construction.
    """
    x, y = lines[first]
    u, v = lines[last]
    n, d = x - u, x - u + v - y
    if not d:
        return Fraction(0), Fraction(0)
    best = max(a * (d - n) + b * n for a, b in lines)
    return Fraction(n, d), Fraction(best - (x * (d - n) + y * n), d)


def switches(seq):
    return sum(a != b for a, b in pairwise(seq))


def analyze(rows0, rows1, a, b):
    left, right = (branch_hits(rows, a, b) for rows in (rows0, rows1))
    if sum(left[0]) != sum(right[0]):
        raise ArithmeticError("Record law depends on cause")
    lines = list(zip(scores(left), scores(right), strict=True))
    parts = regions(lines)
    for p, ids in parts:
        check_direct(left, right, p, ids[0])
    chosen = [ids[0] for p, ids in parts]
    interior = chosen[1::2]
    endpoints = {chosen[0], chosen[-1]}
    tie_only = set(chosen) - set(interior)
    anywhere = {i for p, ids in parts for i in ids}
    on_open = {i for p, ids in parts[1::2] for i in ids}
    cross, loss = endpoint_loss(lines, chosen[0], chosen[-1])
    if bool(loss) != any(endpoints.isdisjoint(ids) for p, ids in parts[1::2]):
        raise ArithmeticError("Endpoint test failed")
    audit = [i >= 2 for i in chosen]
    mid = [x + y for x, y in lines]
    mid_loss = max(mid) - max(mid[i] for i in endpoints)
    stats = {
        "openIntervals": len(interior),
        "optimalOnlyAtPoints": len(anywhere - on_open),
        "tieOnlySelected": len(tie_only),
        "interiorTieOnlySelected": len(set(chosen[2:-1:2]) - set(interior) - endpoints),
        "selectedPlans": len(set(chosen)),
        "openCheckSwitches": switches(audit[1::2]),
        "checkSwitches": switches(audit),
        "actionSwitches": switches([PLANS[i][0] for i in chosen]),
        "endpointRegret": int(loss > 0),
        "midpointRegret": int(mid_loss > 0),
    }
    return stats, parts, cross, loss / sum(left[0]), mid_loss


def run():
    counts, masses = defaultdict(Counter), defaultdict(Counter)
    witnesses = {}
    highest = {}
    probes = total = midpoint = 0
    for record in product(((0, 0), (0, 1), (1, 0), (1, 1)), repeat=4):
        left, right = (channels(record, quarters)[0] for quarters in (0, 4))
        mass = sum(left[0])
        for a, b in GRID:
            stats, parts, cross, loss, mid_loss = analyze(left, right, a, b)
            total += mass
            midpoint += mid_loss
            probes += len(parts)
            for name, value in stats.items():
                counts[name][value] += 1
                masses[name][value] += mass
            candidates = {
                "maxIntervals": stats["openIntervals"],
                "maxTieOnlySelected": stats["tieOnlySelected"],
                "maxInteriorTieOnly": stats["interiorTieOnlySelected"],
                "maxOpenCheckSwitches": stats["openCheckSwitches"],
                "maxCheckSwitches": stats["checkSwitches"],
                "maxEndpointLoss": loss,
            }
            for key, score in candidates.items():
                if score > highest.get(key, 0):
                    highest[key] = score
                    witnesses[key] = {
                        "C": "".join(str(row[0]) for row in record),
                        "S": "".join(str(row[1]) for row in record),
                        "ab": [a, b],
                        "boundaryAndMidpointWinners": [
                            [str(p), ids] for p, ids in parts
                        ],
                        "endpointLoss": str(loss),
                        "lossAtP": str(cross),
                    }
    if total != BASE * len(GRID):
        raise ArithmeticError("Unexpected record mass")
    return {
        "experiment": "ASTROLABE",
        "plans": PLANS,
        "records": 256,
        "inputs": len(GRID),
        "probes": probes,
        "counts": counts,
        "mass": {
            k: {i: str(Fraction(n, total)) for i, n in v.items()}
            for k, v in masses.items()
        },
        "meanMidpointRegret": str(Fraction(midpoint, 2 * 256 * total)),
        "witnesses": witnesses,
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
