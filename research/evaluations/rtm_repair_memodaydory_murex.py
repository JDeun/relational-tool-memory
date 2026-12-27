"""MUREX. Identify noise and link rates using report products alone.

Two blocks have independent inputs, swaps and noises conditional on the
same unknown tool role. Inversion sees only population moments of observables.
Paid calibration uses two separate marginal means, never the true event labels.
"""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import isqrt

SIGNS = (1, -1)
CUBE = tuple(product(SIGNS, repeat=3))
ROLES = tuple(product(range(3), SIGNS))
RATES = (Q(1, 2), Q(5, 8), Q(13, 16), Q(15, 16))
SWAPS = (Q(1, 8), Q(3, 8), Q(1, 2))
PAID = (Q(1, 2), Q(3, 4), Q(7, 8))


def block(role, r, p):
    """Exact unnormalized sensor and report law for one hidden role."""
    i, sign = role
    R, P = r.numerator, p.numerator
    nr, np = r.denominator, p.denominator
    law = defaultdict(int)
    for x, y in product(CUBE, repeat=2):
        for swap, w in ((False, np - P), (True, P)):
            a, b = (y, x) if swap else (x, y)
            for e, f in product(SIGNS, repeat=2):
                weight = w * (R if e == 1 else nr - R) * (R if f == 1 else nr - R)
                law[x, y, sign * a[i] * e, sign * b[i] * f] += weight
    if sum(law.values()) != 64 * nr * nr * np:
        raise ArithmeticError("block mass")
    return dict(law)


def features(law):
    """Sufficient sums for two independent draws from the same role."""
    total = sum(law.values())
    vectors = {k: [0, 0, 0] for k in ("plus", "minus", "same", "opposite")}
    counts = {"same": 0, "opposite": 0}
    paired = counts.copy()
    for (x, y, a, b), w in law.items():
        group = (
            "same"
            if x == y
            else "opposite"
            if all(u == -v for u, v in zip(x, y))
            else None
        )
        if group:
            counts[group] += w
            paired[group] += a * b * w
        for i in range(3):
            vectors["plus"][i] += w * (x[i] + y[i]) * a
            vectors["minus"][i] += w * (x[i] - y[i]) * a
            if group:
                vectors[group][i] += w * x[i] * a
    if any(c * 8 != total for c in counts.values()):
        raise ArithmeticError("conditioning probability")

    def cross(left, right):
        # Dot the conditional means before marginalizing the common role.
        denom = counts.get(left, total) * counts.get(right, total)
        return Q(sum(a * b for a, b in zip(vectors[left], vectors[right])), denom)

    return {
        "same_report_product": Q(paired["same"], counts["same"]),
        "opposite_report_product": Q(paired["opposite"], counts["opposite"]),
        "same_cross_same": cross("same", "same"),
        "same_cross_opposite": cross("same", "opposite"),
        "plus_cross_plus": cross("plus", "plus"),
        "plus_cross_minus": cross("plus", "minus"),
    }


def recover(square, mixed):
    """Nonnegative noise correlation convention. p is absent at zero signal."""
    if square < 0 or square > 1 or abs(mixed) > square:
        raise ValueError("inconsistent moments")
    root = Q(isqrt(square.numerator), isqrt(square.denominator))
    if root * root != square:
        raise ValueError("not a rational square")
    return (1 + root) / 2, (1 - mixed / square) / 2 if square else None


def passive(r, p):
    by_role = []
    for i, sign in ROLES:
        law = block((i, sign), r, p)
        # The role direction is unknown. Flipping it and the noise direction
        # preserves the whole single-block law and thus any repeated history.
        if law != block((i, -sign), 1 - r, p):
            raise ArithmeticError("direction alias")
        if r == Q(1, 2) and len(set(law.values())) != 1:
            raise ArithmeticError("zero-signal observations")
        by_role.append(features(law))
    if any(row != by_role[0] for row in by_role):
        raise ArithmeticError("unknown role matters")
    moments = by_role[0]
    square, mixed = moments["plus_cross_plus"], moments["plus_cross_minus"]
    if not (
        square
        == moments["same_cross_same"]
        == moments["same_report_product"]
        == -moments["opposite_report_product"]
        == (2 * r - 1) ** 2
        and mixed == moments["same_cross_opposite"] == square * (1 - 2 * p)
    ):
        raise ArithmeticError("moment identities")
    inferred = recover(square, mixed)
    if inferred != (r, p if r > Q(1, 2) else None):
        raise ArithmeticError("rate inversion")
    return {"r": r, "p": p, "moments": moments, "recovered": inferred}


def report_mean(rate, m):
    """Report is +1 for swapped or executed, -1 otherwise."""
    result = sum(
        truth * noise * p * w
        for truth, p in ((1, rate), (-1, 1 - rate))
        for noise, w in ((1, m), (-1, 1 - m))
    )
    if result != (2 * rate - 1) * (2 * m - 1):
        raise ArithmeticError("paid report mean")
    return result


def invert_paid(p, link, execution):
    """Triangular inversion without using finite-grid coincidences."""
    if p is None or 2 * p == 1:
        return None, None
    accuracy = link / (2 * p - 1)
    m = (1 + accuracy) / 2
    q = (1 + execution / accuracy) / 2 if accuracy else None
    return m, q


def grid(rows):
    groups = defaultdict(list)
    for row in rows:
        r, p = row["r"], row["p"]
        for m, q in product(PAID, repeat=2):
            link = report_mean(p, m)
            execution = report_mean(q, m)
            state = (r, p, m, q)
            estimates = (
                *row["recovered"],
                *invert_paid(row["recovered"][1], link, execution),
            )
            if any(
                v is not None and v != actual for v, actual in zip(estimates, state)
            ):
                raise ArithmeticError("paid inversion")
            moments = row["moments"]
            key = (
                moments["plus_cross_plus"],
                moments["plus_cross_minus"],
                link,
                execution,
            )
            groups[key].append(state)
    out = []
    for key, states in sorted(groups.items()):
        identified = [
            values[0] if len(set(values)) == 1 else None for values in zip(*states)
        ]
        r, p = recover(*key[:2])
        triangular = (r, p, *invert_paid(p, *key[2:]))
        if any(
            value is not None and value != other
            for value, other in zip(triangular, identified)
        ):
            raise ArithmeticError("unexpected grid collision")
        out.append(
            {
                "moments": key,
                "states": states,
                "grid_identified": identified,
                "triangular": triangular,
            }
        )
    return out


def study():
    rows = [passive(r, p) for r, p in product(RATES, SWAPS)]
    groups = grid(rows)
    n = sum(len(g["states"]) for g in groups)
    if n != len(rows) * len(PAID) ** 2:
        raise ArithmeticError("missing configurations")
    return {
        "passive": rows,
        "paid_groups": groups,
        "paid_combinations": n,
        "paid_distinct": len(groups),
        "full_grid_identified": sum(len(g["states"]) == 1 for g in groups),
        "full_triangular_recovery": sum(
            len(g["states"]) for g in groups if None not in g["triangular"]
        ),
        "parameter_order": ["r", "p", "m", "q"],
        "moment_order": [
            "plus_cross_plus",
            "plus_cross_minus",
            "link_signed",
            "execution_signed",
        ],
        "direction_alias_verified": True,
        "passive_m_q_observable": False,
        "scope": "Population moments, same hidden role across two blocks. Plus and minus are (sensor1 +/- sensor2) times report1. Cross means the dot product across independent blocks. Paid reports sample unscreened events. Null triangular entries indicate division not available, not a general impossibility theorem. No finite sample or cost claim.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )
