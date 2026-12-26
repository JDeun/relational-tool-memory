"""MAINYARD. Verifiable bounds on plan codes under arbitrary optimal tie choices."""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product

import rtm_repair_memodaydory_astrolabe as ast
from rtm_repair_memodaydory_bulwark import PRIORS, bits
from rtm_repair_memodaydory_windward import BASE, channels


def options(left, right):
    """One bit mask per prior, including every maximizing complete plan."""
    masks = []
    for n in PRIORS:
        values = [(8 - n) * x + n * y for x, y in zip(left, right, strict=True)]
        best = max(values)
        masks.append(sum(1 << i for i, v in enumerate(values) if v == best))
    return tuple(masks)


def priority(row):
    return tuple((mask & -mask).bit_length() - 1 for mask in row)


def incompatible(x, y):
    return any(not a & b for a, b in zip(x, y, strict=True))


def intersect(x, y):
    return tuple(a & b for a, b in zip(x, y, strict=True))


def covers(word, row):
    return all(mask & (1 << plan) for plan, mask in zip(word, row, strict=True))


def verify(rows, clique, words):
    """The encoder is the first compatible word in the ordered witness book."""
    if not all(incompatible(rows[i], rows[j]) for i, j in combinations(clique, 2)):
        raise ArithmeticError("Invalid lower bound")
    if not all(any(covers(word, row) for word in words) for row in rows):
        raise ArithmeticError("Missing optimal word")
    if not 1 <= len(clique) <= len(words) <= len(rows):
        raise ArithmeticError("Inconsistent bounds")


def greedy_clique(order, rows):
    group = []
    for i in order:
        if all(incompatible(rows[i], rows[j]) for j in group):
            group.append(i)
    return group


def merge(order, rows):
    """Require a common plan at every prior, not only pairwise overlap."""
    groups = []
    for i in order:
        row = rows[i]
        for j, current in enumerate(groups):
            common = intersect(row, current)
            if all(common):
                groups[j] = common
                break
        else:
            groups.append(row)
    return sorted(set(map(priority, groups)))


def solve(rows):
    representatives = {}
    for i, row in enumerate(rows):
        representatives.setdefault(row, i)
    order = sorted(
        representatives.values(), key=lambda i: sum(m.bit_count() for m in rows[i])
    )
    canonical = sorted(set(map(priority, rows)))
    clique = greedy_clique(order, rows)
    best = canonical
    if len(clique) < len(best):
        degree = {i: sum(incompatible(rows[i], rows[j]) for j in order) for i in order}
        hard = sorted(order, key=lambda i: -degree[i])
        for seq in (hard, order, order[::-1]):
            trial = greedy_clique(seq, rows)
            if len(trial) > len(clique):
                clique = trial
            candidate = merge(seq, rows)
            if len(candidate) < len(best):
                best = candidate
            if len(clique) == len(best):
                break
    verify(rows, clique, best)
    return len(canonical), clique, best


def encode(words):
    """A hexadecimal digit indexes one of the 14 plans."""
    return ["".join(format(i, "x") for i in word) for word in words]


def run():
    events = Counter()
    mass = Counter()
    histograms = defaultdict(Counter)
    certs = []
    total = 0
    for record in product(((0, 0), (0, 1), (1, 0), (1, 1)), repeat=4):
        left, right = (channels(record, k)[0] for k in (0, 4))
        weight = sum(left[0])
        if weight != sum(right[0]):
            raise ArithmeticError("Record depends on prior")
        total += weight
        rows = [
            options(
                ast.scores(ast.branch_hits(left, a, b)),
                ast.scores(ast.branch_hits(right, a, b)),
            )
            for a, b in ast.GRID
        ]
        canonical, clique, words = solve(rows)
        lo, hi = len(clique), len(words)
        low, high, old = map(bits, (lo, hi, canonical))
        if not lo <= hi <= canonical:
            raise ArithmeticError("Tie freedom increased code count")
        certs.append([canonical, clique, encode(words)])
        stats = {
            "canonicalCodes": canonical,
            "lowerCodes": lo,
            "upperCodes": hi,
            "canonicalBits": old,
            "lowerBits": low,
            "upperBits": high,
        }
        for key, value in stats.items():
            histograms[key][value] += 1
        flags = {
            "exactCodes": lo == hi,
            "exactBits": low == high,
            "overTwo": low > 2,
            "possiblyOverTwo": high > 2,
            "overFour": low > 4,
            "possiblyOverFour": high > 4,
            "canonicalOverTwo": old > 2,
            "canonicalOverFour": old > 4,
            "codesSaved": hi < canonical,
            "possiblyCodesSaved": lo < canonical,
            "bitsSaved": high < old,
            "possiblyBitsSaved": low < old,
        }
        for key, on in flags.items():
            events[key] += int(on)
            mass[key] += weight * int(on)
    if total != BASE:
        raise ArithmeticError("Incorrect total")
    return {
        "experiment": "MAINYARD",
        "plans": ast.PLANS,
        "priors": [str(Fraction(n, 8)) for n in PRIORS],
        "order": "Records indexed by binary C0 S0 C1 S1 C2 S2 C3 S3. Inputs indexed by a then b, odd sixteenths, both ascending, zero based.",
        "certificate": "[canonical count, incompatible input indices, decoder words]. Each hex digit is a plan ID in prior order. Encode by the first compatible word.",
        "certificates": certs,
        "histograms": histograms,
        "events": events,
        "mass": {key: str(Fraction(v, total)) for key, v in mass.items()},
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
