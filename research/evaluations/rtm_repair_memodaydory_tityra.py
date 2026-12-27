"""TITYRA. Information about redraws from one forced and one passive triple."""

import json
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import ceil, isqrt, prod

SIGNS = (-1, 1)
ORDERS = tuple(permutations((-1, 0, 1)))
TRIPLES = tuple(product(SIGNS, repeat=3))
CHANNELS = ((Q(9, 16), Q(9, 16)), (Q(9, 16), Q(9, 32)), (Q(1, 4), Q(1, 4)))
REDRAWS = (Q(1, 4), Q(1, 2))
DEVICES = 4096


def likelihood(x, order, rho, r):
    return prod(1 + rho * b * z * r for b, z in zip(x, order, strict=True)) / 8


def endpoints(rho0, rho1):
    """Each row holds the probabilities for no redraw and a uniform redraw."""
    old = {(x, u): likelihood(x, u, rho0, 1) for x in TRIPLES for u in ORDERS}
    # Draw the hidden direction once, not independently for each current kind.
    now = {
        (y, v): sum(likelihood(y, v, rho1, r) for r in SIGNS) / 2
        for y in TRIPLES
        for v in ORDERS
    }
    rows = {}
    for x, y in product(TRIPLES, repeat=2):
        same = sum(old[x, u] * now[y, u] for u in ORDERS) / 6
        fresh = sum(old[x, u] * now[y, v] for u, v in product(ORDERS, repeat=2)) / 36
        rows[x + y] = (same, fresh)
    assert all(sum(col) == 1 for col in zip(*rows.values(), strict=True))
    return rows


def odd(x):
    return None if abs(sum(x)) == 3 else x.index(-sum(x))


def group(record):
    a, b = odd(record[:3]), odd(record[3:])
    if a is None or b is None:
        return "other"
    return "match" if a == b else "different"


def low_order(rows):
    # All probabilities are affine in h. Endpoint equality suffices for all h.
    checked = 0
    for degree in (1, 2, 3):
        for indices in combinations(range(6), degree):
            diff = sum(
                (p1 - p0) * prod(x[i] for i in indices) for x, (p0, p1) in rows.items()
            )
            assert diff == 0
            checked += 1
    return checked


def root_interval(square, digits=12):
    """Exact outward rounding of an irrational square root."""
    unit = 10**digits
    lo = isqrt(square.numerator * unit**2 // square.denominator)
    hi = lo if Q(lo, unit) ** 2 == square else lo + 1
    return [Q(lo, unit), Q(hi, unit)]


def bounds(info):
    variance = 1 / (DEVICES * info)
    return {
        "variance_bound_4096": variance,
        "sd_bound_4096": root_interval(variance),
        "min_devices": ceil(100 / info),
    }


def check(rows, rho0, rho1, h):
    masses = dict.fromkeys(("match", "different", "other"), Q(0))
    slopes = masses.copy()
    raw = Q(0)
    skipped = Q(0)
    for x, (p0, p1) in rows.items():
        tag = group(x)
        dp = p1 - p0
        p = p0 + h * dp
        assert p > 0
        if tag == "other":
            assert dp == 0
        if odd(x[:3]) is None:
            skipped += p
        raw += dp**2 / p
        masses[tag] += p
        slopes[tag] += dp
    scores = {tag: slopes[tag] / m for tag, m in masses.items()}
    for x, (p0, p1) in rows.items():
        slope = p1 - p0
        assert slope == scores[group(x)] * (p0 + h * slope)
    grouped = sum(masses[k] * scores[k] ** 2 for k in scores)
    # Analytic cross-check conditioning on two nonunanimous triples.
    a, b = rho0**2, rho1**2
    both = (3 + a) * (3 + b) / 16
    gap = 8 * a * b / (3 * (3 + a) * (3 + b))
    match = Q(1, 3) + (1 - h) * gap
    assert masses["match"] == both * match and masses["different"] == both * (1 - match)
    assert skipped == (1 - a) / 4
    assert raw == grouped == both * gap**2 / (match * (1 - match))
    return {
        "rho0": rho0,
        "rho1": rho1,
        "h": h,
        "mass": masses,
        "score": scores,
        "match_given_both": match,
        "info": raw,
        "grouped_info": grouped,
        "skip_probability": skipped,
        "events": 6 - 3 * skipped,
        "events_4096": DEVICES * (6 - 3 * skipped),
        "saved_events": 3 * skipped,
        "score_recovered": True,
        "other_invariant": True,
        **bounds(raw),
    }


def study():
    out = []
    for rho0, rho1 in CHANNELS:
        rows = endpoints(rho0, rho1)
        count = low_order(rows)
        for h in REDRAWS:
            out.append({**check(rows, rho0, rho1, h), "low_order_checked": count})
    return {"devices": DEVICES, "rows": out}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
