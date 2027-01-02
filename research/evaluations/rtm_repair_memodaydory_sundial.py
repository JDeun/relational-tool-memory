"""SUNDIAL. Enumerate two-event histories and plan on an independent new tool."""

import json
from fractions import Fraction
from functools import cache
from itertools import combinations_with_replacement, product
from math import comb, factorial, prod

SIGMAS = (-1, 0, 1)
KINDS = ("F", "Z", "joint")
ANSWERS = tuple(product((0, 1), repeat=2))  # F first, then Z
PAST_DEN = 12 * 64**2
FUTURE_DEN = 12 * 64**3


def tools(sigma):
    """Yield masses over 12, with P(F=1) and P(E=1) in eighths."""
    for p, d in ((1, 1), (4, -2), (7, 1)):
        yield 2 - sigma * d, p, 1
        yield 2 + sigma * d, p, 7


def event(p, e, f, z):
    return (p if f else 8 - p) * (e if f ^ z else 8 - e)


def past_bins():
    """Check equality of raw likelihood vectors within all six bins."""
    groups = {}
    for (f, z), (g, y) in product(ANSWERS, repeat=2):
        key = (f == g, (f ^ z) + (g ^ y))
        masses = tuple(
            sum(w * event(p, e, f, z) * event(p, e, g, y) for w, p, e in tools(s))
            for s in SIGMAS
        )
        groups.setdefault(key, []).append(masses)
    bins = []
    for (equal, errors), vectors in sorted(groups.items()):
        if len(set(vectors)) != 1:
            raise ArithmeticError("raw history likelihood varies within a bin")
        masses = tuple(len(vectors) * v for v in vectors[0])
        if errors == 1 and len(set(masses)) != 1:
            raise ArithmeticError("mixed error bin depends on sigma")
        bins.append(
            {
                "equal_F": equal,
                "E_sum": errors,
                "records": len(vectors),
                "masses": masses,
            }
        )
    return bins


def merge_mixed(bins):
    keep = [b["masses"] for b in bins if b["E_sum"] != 1]
    mixed = [b["masses"] for b in bins if b["E_sum"] == 1]
    return keep + [tuple(map(sum, zip(*mixed, strict=True)))]


def posteriors(n, masses):
    """Joint masses by sigma, including the histogram multinomial coefficient."""
    labels = range(len(masses))
    for sample in combinations_with_replacement(labels, n):
        counts = [sample.count(i) for i in labels]
        multiplicity = factorial(n) // prod(map(factorial, counts))
        yield tuple(
            multiplicity
            * prod(mass[i] ** k for mass, k in zip(masses, counts, strict=True))
            for i in range(3)
        )


def probe(p, e, channel, bit):
    one = 8 * e if channel == "E" else p * (8 - e) + (8 - p) * e
    return one if bit else 64 - one


@cache
def future(path):
    """P(path, F, Z | sigma) in FUTURE_DEN units, sharing p and H across events."""
    rows = []
    for s in SIGMAS:
        row = [0] * 4
        for w, p, e in tools(s):
            mass = w * 64 ** (2 - len(path))
            mass *= prod(probe(p, e, channel, bit) for channel, bit in path)
            for i, (f, z) in enumerate(ANSWERS):
                row[i] += mass * event(p, e, f, z)
        rows.append(tuple(row))
    if any(lo + hi != 2 * mid for lo, mid, hi in zip(*rows, strict=True)):
        raise ArithmeticError("future law is not affine in sigma")
    return tuple(rows)


def stop(masses, kind, answer, depth):
    """Unconditional masses for 2H, J, checks and 128 times net value."""
    if kind == "joint":
        f, z = ANSWERS[answer]
        hits = sum(
            m * ((a == f) + (b == z)) for m, (a, b) in zip(masses, ANSWERS, strict=True)
        )
        joint = masses[answer]
    else:
        pos = 0 if kind == "F" else 1
        joint = sum(
            m for m, bits in zip(masses, ANSWERS, strict=True) if bits[pos] == answer
        )
        hits = 2 * joint
    checks = depth * sum(masses)
    return hits, joint, checks, 32 * hits + 64 * joint - checks


def tree(kind, path=()):
    stops = [
        tuple(stop(row, kind, answer, len(path)) for row in future(path))
        for answer in range(4 if kind == "joint" else 2)
    ]
    branches = []
    if len(path) < 2:
        for channel in ("Z", "E"):
            branches.append(tuple(tree(kind, path + ((channel, b),)) for b in (0, 1)))
    return stops, branches


def plan(node, weights):
    """Optimize one common policy. Retain its three conditional score vectors."""
    total = sum(weights)
    signed = weights[2] - weights[0]

    def value(scores):
        lo, mid, hi = (row[3] for row in scores)
        full = weights[0] * lo + weights[1] * mid + weights[2] * hi
        if full != total * mid + signed * (hi - mid):
            raise ArithmeticError("posterior mean changes an action value")
        return full

    def visit(node):
        stops, branches = node
        options = list(stops)
        for left, right in branches:
            # Each child already includes the likelihood of its whole path.
            a, b = visit(left), visit(right)
            options.append(
                tuple(
                    tuple(x + y for x, y in zip(u, v, strict=True))
                    for u, v in zip(a, b, strict=True)
                )
            )
        # Stable max: ascending answers, then Z, then E.
        return max(options, key=value)

    return visit(node)


def map_index(weights):
    return weights.index(max(weights))


def summarize(totals, denominator):
    return {
        name: str(Fraction(v, denominator * scale))
        for name, v, scale in zip(
            ("H", "J", "checks", "net"), totals, (2, 1, 1, 128), strict=True
        )
    }


def evaluate(n, kind, histories):
    node = tree(kind)
    fixed = [plan(node, w) for w in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    oracle = tuple(fixed[i][i] for i in range(3))
    totals = {key: [0] * 4 for key in ("full", "zero", "map", "oracle")}
    for w in histories:
        methods = {
            "full": plan(node, w),
            "zero": fixed[1],
            "map": fixed[map_index(w)],
            "oracle": oracle,
        }
        for method, scores in methods.items():
            for weight, row in zip(w, scores, strict=True):
                for i, v in enumerate(row):
                    totals[method][i] += weight * v
    denominator = 3 * PAST_DEN**n * FUTURE_DEN
    return {
        "n": n,
        "kind": kind,
        "histograms": len(histories),
        **{k: summarize(v, denominator) for k, v in totals.items()},
    }


def study():
    bins = past_bins()
    masses = merge_mixed(bins)
    rows = []
    for n in (0, 1, 2, 4, 8, 16):
        histories = list(posteriors(n, masses))
        if len(histories) != comb(n + 4, 4) or any(
            sum(column) != PAST_DEN**n for column in zip(*histories, strict=True)
        ):
            raise ArithmeticError("history mass mismatch")
        rows.extend(evaluate(n, kind, histories) for kind in KINDS)
    return {
        "study": "SUNDIAL",
        "sigma_order": SIGMAS,
        "bin_denominator": PAST_DEN,
        "bins": bins,
        "six_bin_sufficient": True,
        "mixed_bins_sigma_independent": True,
        "future_affine_and_mean_values_exact": True,
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, indent=2))
