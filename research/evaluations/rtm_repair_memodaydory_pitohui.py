"""PITOHUI: exact identification under a persistent execution reversal."""

import json
from fractions import Fraction
from itertools import product
from math import comb

COUNTS = (0, 1, 3, 7, 15)
SIGNS = (-1, 1)
STATES = tuple(product(SIGNS, repeat=2))


def likelihood(n, positive, signal):
    """Numerator of a count likelihood with common denominator 8**n."""
    matches = positive if signal == 1 else n - positive
    return comb(n, positive) * 7**matches


def majority(n):
    """Independent check for one fixed balanced sign, with fair ties."""
    votes = sum(
        comb(n, k) * 7**k * (2 if 2 * k > n else 1) for k in range((n + 1) // 2, n + 1)
    )
    return Fraction(votes, 2 * 8**n)


def optimal_hits(markers, probes):
    """Sum winning posterior masses for marginal and joint MAP decisions."""
    totals = {"R": 0, "H": 0, "joint": 0}
    mass = 0
    for x, y in product(range(markers + 1), range(probes + 1)):
        weights = {
            (r, h): likelihood(markers, x, r * h) * likelihood(probes, y, h)
            for r, h in STATES
        }
        mass += sum(weights.values())
        totals["R"] += max(sum(weights[r, h] for h in SIGNS) for r in SIGNS)
        totals["H"] += max(sum(weights[r, h] for r in SIGNS) for h in SIGNS)
        totals["joint"] += max(weights.values())
    assert mass == 4 * 8 ** (markers + probes)
    hits = {key: Fraction(value, mass) for key, value in totals.items()}
    # RH and H are independent fair signs. R is correct when both votes
    # agree with their targets or both votes are wrong.
    a, b = majority(markers), majority(probes)
    assert hits == {"R": a * b + (1 - a) * (1 - b), "H": b, "joint": a * b}
    return hits


def unknown_direction_limit():
    """Infinite samples identify only the two noisy channels' mean signs."""
    groups = {}
    for r, h, b in product(SIGNS, repeat=3):
        groups.setdefault((r * h, b * h), []).append((r, h, b))
    assert len(groups) == 4
    assert all(len(group) == 2 for group in groups.values())
    for first, second in groups.values():
        assert second == tuple(-v for v in first)
    winners = sum(
        max(sum(r == sign for r, _, _ in group) for sign in SIGNS)
        for group in groups.values()
    )
    return {
        "classes": [
            {"RH": rh, "BH": bh, "states_RHB": group}
            for (rh, bh), group in sorted(groups.items())
        ],
        "R": Fraction(winners, 8),
    }


def study():
    rows = [
        {"markers": m, "probes": n, **optimal_hits(m, n)}
        for m, n in product(COUNTS, repeat=2)
    ]
    no_probe_chance = all(
        row["R"] == Fraction(1, 2) for row in rows if not row["probes"]
    )
    limit = unknown_direction_limit()
    assert no_probe_chance and limit["R"] == Fraction(1, 2)
    return {
        "rows": rows,
        "no_probe_R_chance": no_probe_chance,
        "unknown_B_infinite": limit,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
