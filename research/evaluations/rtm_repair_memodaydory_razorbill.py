"""RAZORBILL. Integrate binary probe value with one unresolved probability.

All joint masses use a denominator of 8 * 4 * 32 * 4 * 16. The seven
rows are the no-probe observation, then responses 0 and 1 for each probe.
Prefix tables are reusable across settings, and boundary locations across
distributions. The exhaustive audit is separate from the prefix method.
"""

import json
from fractions import Fraction
from itertools import product
from typing import NamedTuple

N = 33
DEN = 8 * 4 * 32 * 4 * 16
FEE = DEN // 64
ACTIONS = ("none", "source", "A", "B")
SOURCES = ((1, 15), (5, 11), (13, 3), (3, 7))
ENDS = ((0, 4), (4, 0), (1, 4), (3, 0), (3, 4))
WEIGHTS = {
    "flat": tuple(1 for i in range(N)),
    "rising": tuple(i + 1 for i in range(N)),
    "falling": tuple(N - i for i in range(N)),
    "center": tuple(1 + min(i, N - 1 - i) for i in range(N)),
}


def joint(q8, first, known4, ends4, source16, i):
    """Enumerate the independent source and both latent command bits."""
    cells = [[0, 0] for _ in range(7)]
    a, b = ((i, 32), (known4, 4)) if first else ((known4, 4), (i, 32))
    for r, x, y in product((0, 1), repeat=3):
        weight = (
            (q8 if r else 8 - q8)
            * (a[0] if x else a[1] - a[0])
            * (b[0] if y else b[1] - b[0])
        )
        if not weight:
            continue
        pos = ends4[y if r else x]
        neg = weight * (4 - pos)
        pos *= weight
        cells[0][0] += 16 * neg
        cells[0][1] += 16 * pos
        for offset, rate in ((1, source16[r]), (3, 2 + 12 * x), (5, 2 + 12 * y)):
            cells[offset][0] += (16 - rate) * neg
            cells[offset][1] += (16 - rate) * pos
            cells[offset + 1][0] += rate * neg
            cells[offset + 1][1] += rate * pos
    if sum(cells[0]) != DEN or any(
        sum(cells[j]) + sum(cells[j + 1]) != DEN for j in (1, 3, 5)
    ):
        raise ArithmeticError("Joint mass normalization failed")
    return cells


def prefix(weights):
    mass = [0]
    moment = [0]
    for i, w in enumerate(weights):
        mass.append(mass[-1] + w)
        moment.append(moment[-1] + i * w)
    return mass, moment


class Cut(NamedTuple):
    intercept: tuple
    slope: tuple
    initial: int
    boundary: int
    probes: int

    def mask(self):
        """Bit i encodes a positive decision on reading i/32."""
        left = (1 << self.boundary) - 1
        return left if self.initial else ((1 << N) - 1) ^ left


def split(start, end):
    """Find the first grid index at which the preferred answer changes."""
    slope = tuple((b - a) // (N - 1) for a, b in zip(start, end, strict=True))
    if any(a + (N - 1) * m != b for a, m, b in zip(start, slope, end, strict=True)):
        raise ValueError("Endpoint scale does not allow an integral slope")
    initial = int(start[1] > start[0])
    if initial == (end[1] > end[0]):
        return Cut(tuple(start), slope, initial, N, 0)
    lo, hi = 1, N - 1
    probes = 0
    while lo < hi:
        j = (lo + hi) // 2
        positive = start[1] + slope[1] * j > start[0] + slope[0] * j
        probes += 1
        if positive == initial:
            lo = j + 1
        else:
            hi = j
    return Cut(tuple(start), slope, initial, lo, probes)


def integrate(cut, table):
    """Return exact optimum and mean-imputation mass for one response."""
    mass, moment = table
    a, b = cut.initial, 1 - cut.initial
    k = cut.boundary
    base, step = cut.intercept, cut.slope
    total = base[a] * mass[k] + step[a] * moment[k]
    total += base[b] * (mass[-1] - mass[k]) + step[b] * (moment[-1] - moment[k])
    # For affine joint masses, evaluating at the mean equals averaging
    # each line before taking its maximum, with the same scale as total.
    proxy = max(base[z] * mass[-1] + step[z] * moment[-1] for z in (0, 1))
    return total, proxy


def nets(hits, mass):
    return (hits[0], *(hits[k] + hits[k + 1] - mass * FEE for k in (1, 3, 5)))


def compressed(cuts, table):
    actual, proxy = zip(*(integrate(c, table) for c in cuts), strict=True)
    return nets(actual, table[0][-1]), nets(proxy, table[0][-1])


def exhaustive(rows, weights):
    hits = [0] * 7
    for row, w in zip(rows, weights, strict=True):
        for k, (neg, pos) in enumerate(row):
            hits[k] += w * max(neg, pos)
    return nets(hits, sum(weights))


def choose(values):
    return max(range(len(values)), key=values.__getitem__)


def new_group():
    return {
        "conditions": 0,
        "policyMismatches": 0,
        "netMismatches": 0,
        "meanActionChanges": 0,
        "meanWorse": 0,
        "maxRegret": Fraction(0),
        "totalRegret": Fraction(0),
        "optimal": dict.fromkeys(ACTIONS, 0),
    }


def study():
    tables = {k: prefix(ws) for k, ws in WEIGHTS.items()}
    groups = {k: new_group() for k in ("all", "A", "B", *WEIGHTS)}
    examples = dict.fromkeys(groups)
    shapes = changes = probes = worst = decisions = 0
    for q, first, p, ends, src in product(
        (1, 3, 4, 5, 7), (0, 1), range(5), ENDS, SOURCES
    ):
        shapes += 1
        params = (q, first, p, ends, src)
        cuts = [
            split(a, b)
            for a, b in zip(joint(*params, 0), joint(*params, 32), strict=True)
        ]
        probes += sum(c.probes for c in cuts)
        worst = max(worst, max(c.probes for c in cuts))
        changes += sum(c.boundary < N for c in cuts)
        # Only the independent exhaustive side enumerates interior joints.
        rows = [joint(*params, i) for i in range(N)]
        for k, c in enumerate(cuts):
            witness = sum((row[k][1] > row[k][0]) << i for i, row in enumerate(rows))
            decisions += (witness ^ c.mask()).bit_count()
        for name, weights in WEIGHTS.items():
            reference = exhaustive(rows, weights)
            exact, proxy = compressed(cuts, tables[name])
            winner = choose(reference)
            selected = choose(proxy)
            scale = DEN * sum(weights)
            regret = Fraction(reference[winner] - reference[selected], scale)
            for key in ("all", "AB"[first], name):
                g = groups[key]
                g["conditions"] += 1
                g["policyMismatches"] += winner != choose(exact)
                g["netMismatches"] += reference != exact
                g["meanActionChanges"] += winner != selected
                g["meanWorse"] += regret > 0
                g["totalRegret"] += regret
                g["optimal"][ACTIONS[winner]] += 1
                if regret > g["maxRegret"]:
                    g["maxRegret"] = regret
                    examples[key] = {
                        "q": Fraction(q, 8),
                        "first": "AB"[first],
                        "known": Fraction(p, 4),
                        "u": Fraction(ends[0], 4),
                        "v": Fraction(ends[1], 4),
                        "sourcePositiveRates": [Fraction(r, 16) for r in src],
                        "distribution": name,
                        "mean": Fraction(tables[name][1][-1], 32 * sum(weights)),
                        "nets": [Fraction(z, scale) for z in reference],
                        "proxyNets": [Fraction(z, scale) for z in proxy],
                        "best": ACTIONS[winner],
                        "chosen": ACTIONS[selected],
                        "regret": regret,
                    }
    for g in groups.values():
        g["meanRegret"] = g.pop("totalRegret") / g["conditions"]
    n = groups["all"]["conditions"]
    if n != 4000:
        raise ArithmeticError("Incomplete grid")
    work = {
        "sharedShapes": shapes,
        "prefixBuildPoints": N * len(tables),
        "exhaustiveJointEnumerations": shapes * N,
        "exhaustivePointVisits": n * N,
        "exhaustiveResponseMaxima": 7 * N * n,
        "compressedJointEnumerations": shapes * 2,
        "linePairs": 7 * shapes,
        "endpointComparisons": 14 * shapes,
        "changingPairs": changes,
        "interiorComparisons": probes,
        "maxInteriorPerPair": worst,
        "responseIntegrals": 7 * n,
        "decisionMismatches": decisions,
    }
    return {
        "summary": {**groups["all"], "work": work},
        "byFirst": {k: groups[k] for k in ("A", "B")},
        "byDistribution": {k: groups[k] for k in WEIGHTS},
        "actions": ACTIONS,
        "examples": examples,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
        )
    )
