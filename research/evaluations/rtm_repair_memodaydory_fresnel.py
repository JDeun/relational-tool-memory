"""FRESNEL. Allocate equal audit mass to error discovery or decision value."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import comb, lcm, prod
from typing import NamedTuple

import rtm_repair_memodaydory_davis as d
import rtm_repair_memodaydory_deneb as den

N = 8
RATES = tuple(Q(i, 16) for i in (0, 1, 2, 4, 8))
QUOTAS = (Q(1, 16), Q(1, 8), Q(1, 4))
RULES = ("error", "disagree", "value", "random")
UNIT = 128


class Case(NamedTuple):
    history: tuple
    reports: str
    mass: int
    errors: int
    base: int
    gain: int


def channel(c):
    """Integer weights for each ordered report pair, columns D=+1,-1."""
    a, b = c.numerator, c.denominator
    if not 0 <= a <= b:
        raise ValueError("common error probability")
    # A mismatch occurs in each order with probability 7/64 regardless of D.
    same = 49 * (b - a) + a
    opposite = b - a + 49 * a
    rows = {
        "++": (same, opposite),
        "+-": (7 * b, 7 * b),
        "-+": (7 * b, 7 * b),
        "--": (opposite, same),
    }
    return rows, 64 * b


def histories():
    """Sum over the common hidden world *before* conditioning on the reports."""
    worlds = list(product(d.NOISE, d.EDGE, (-1, 0, 1)))
    bins = [d.histogram(d.ep.law(*w)) for w in worlds]
    plus = [(1 + s * (1 - 2 * e)) / 2 for e, _, s in worlds]
    scale = lcm(
        *(x.denominator for row in bins for x in row), *(x.denominator for x in plus)
    )
    counts = [tuple(int(x * scale) for x in row) for row in bins]
    joint = []
    for row, positive in zip(counts, plus, strict=True):
        u = int(scale * positive)
        # The controlled tool and the forecast tool are distinct.
        joint.append(tuple(p * m for p in (u, scale - u) for m in d.mix(row, d.ROWS)))
    rows = []
    for sample, hist, mult in d.histories(N):
        weights = [mult * prod(b[i] for i in sample) for b in counts]
        split = d.mix(weights, joint)
        rows.append((hist, split[:5], split[5:]))
    mass = len(worlds) * scale ** (N + 2)
    if len(rows) != comb(N + 5, 5) or sum(x[0] + y[0] for _, x, y in rows) != mass:
        raise ArithmeticError("history mass")
    return rows, mass


def observe(hist, pos, neg, kernel, forms):
    # Net units = 1/128 times the common probability denominator. den.value
    # already charges for the final natural probe. Both paths pay for reports.
    vp, vn = den.value(forms, pos), den.value(forms, neg)
    for reports, (p, n) in kernel.items():
        merged = tuple(p * x + n * y for x, y in zip(pos, neg, strict=True))
        mass = merged[0]
        if not mass:
            continue
        errors = n * neg[0] if reports[0] == "+" else p * pos[0]
        base = den.value(forms, merged) - mass
        audited = p * vp + n * vn - 2 * mass
        if audited + mass < base:
            raise ArithmeticError("observing D cannot reduce gross value")
        yield Case(hist, reports, mass, errors, base, audited - base)


def ranks(cases):
    """Group scores exactly. A boundary group shares one audit probability."""
    buckets = {key: defaultdict(list) for key in RULES}
    for x in cases:
        buckets["error"][Q(x.errors, x.mass)].append(x)
        buckets["disagree"][x.reports[0] != x.reports[1]].append(x)
        buckets["value"][Q(x.gain, x.mass)].append(x)
        buckets["random"][0].append(x)
    return {
        key: [groups[s] for s in sorted(groups, reverse=True)]
        for key, groups in buckets.items()
    }


def describe(case, total):
    return {
        "history": case.history,
        "reports": case.reports,
        "probability": Q(case.mass, total),
        "error": Q(case.errors, case.mass),
        "gain": Q(case.gain, UNIT * case.mass),
    }


def inversion(by_error, total):
    """Largest gain gap with strictly reversed error order (if any)."""
    worst = None
    result = None
    gap = 0
    for group in by_error:
        if worst is not None:
            for x in group:
                delta = x.gain * worst.mass - worst.gain * x.mass
                if delta > gap * worst.mass * x.mass:
                    gap = Q(delta, worst.mass * x.mass)
                    result = {
                        "higher_error": describe(worst, total),
                        "higher_gain": describe(x, total),
                    }
        for x in group:
            if worst is None or x.gain * worst.mass < worst.gain * x.mass:
                worst = x
    return result


def allocate(groups, quota, total, baseline):
    if not 0 <= quota <= 1:
        raise ValueError("quota")
    left = quota * total
    found = gain = 0
    for group in groups:
        if not left:
            break
        weight = sum(x.mass for x in group)
        take = min(weight, left)
        prob = Q(take, weight)
        found += prob * sum(x.errors for x in group)
        gain += prob * sum(x.gain for x in group)
        left -= take
    if left or found > quota * total:
        raise ArithmeticError("audit quota")
    delta = Q(gain, UNIT * total)
    return {"detected": Q(found, total), "delta": delta, "net": baseline + delta}


def compare(rows, mass, c, kind):
    forms = den.forms(kind)
    kernel, scale = channel(c)
    cases = [x for h, p, n in rows for x in observe(h, p, n, kernel, forms)]
    total = mass * scale
    first_error = Q(1, 8) + 3 * c / 4
    if (
        sum(x.mass for x in cases) != total
        or sum(x.errors for x in cases) != total * first_error
    ):
        raise ArithmeticError("report marginal")
    baseline = Q(sum(x.base for x in cases), UNIT * total)
    all_audited = Q(sum(x.base + x.gain for x in cases), UNIT * total)
    groups = ranks(cases)
    budgets = []
    for quota in QUOTAS:
        result = {
            name: allocate(bucket, quota, total, baseline)
            for name, bucket in groups.items()
        }
        random = result["random"]
        if random["detected"] != quota * first_error or random["delta"] != quota * (
            all_audited - baseline
        ):
            raise ArithmeticError("random allocation")
        for method in result.values():
            if (
                method["net"] > result["value"]["net"]
                or method["detected"] > result["error"]["detected"]
            ):
                raise ArithmeticError("ranking failure")
        budgets.append({"quota": quota, **result})
    return {
        "kind": kind,
        "c": c,
        "first_error": first_error,
        "no_audit": baseline,
        "always_audit": all_audited,
        "witness": inversion(groups["error"], total),
        "budgets": budgets,
    }


def study():
    rows, mass = histories()
    results = [compare(rows, mass, c, kind) for kind in den.KINDS for c in RATES]
    for kind in den.KINDS:
        if len({z["always_audit"] for z in results if z["kind"] == kind}) != 1:
            raise ArithmeticError("a full audit must eliminate report noise")
    return {
        "study": "FRESNEL",
        "histograms": len(rows),
        "n": N,
        "cost": Q(1, UNIT),
        "rates": RATES,
        "quotas": QUOTAS,
        "rules": RULES,
        "units": "Per forecast. The report pair is mandatory. Net includes pair, audit and natural probe fees. Delta is relative to no audit. Detected counts audited first-report errors per forecast. Equal scores share the same audit probability.",
        "rows": results,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
