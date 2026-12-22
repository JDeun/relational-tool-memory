"""R7575. Update a source preference with two later checks per source."""

from math import comb

import numpy as np
import rtm_repair_memoaudit_policy as audit

io, PINS, RATES = audit.io, audit.PINS, audit.RATES
REG = "ad14cfc1fe00590d9f0999d634cc048cec015d9b"
OPTIONS = ("posterior", "old", "recent", "pool", "hidden")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoupdate-{label}.json"


DEST = file(7575, "policy")


def prior_counts():
    # Each entry is a numerator over 20**12. Use Python integers for the
    # posterior odds and future flags, whose joint mass exceeds signed int64.
    def pmf(n, k, r):
        return comb(n, k) * r**k * (20 - r) ** (n - k)

    rates = np.rint(20 * RATES).astype(int).tolist()
    mass = np.empty((5, 2, 5, 5, 3, 3), np.int64)
    for j, (p, q) in enumerate(rates):
        for shift, (l, r) in enumerate(((p, q), (q, p))):
            for a, b, c, d in np.ndindex(5, 5, 3, 3):
                mass[j, shift, a, b, c, d] = (
                    pmf(4, a, p) * pmf(4, b, q) * pmf(2, c, l) * pmf(2, d, r)
                )
    np.testing.assert_array_equal(mass.sum((2, 3, 4, 5)), 20**12)
    return mass


def preference(gap):
    return 1 if gap > 0 else 2 if gap < 0 else 0


def rule(mass):
    plan = np.zeros((5, 5, 3, 3, 5), np.int8)
    advantage = np.zeros(plan.shape[:-1], float)
    rates = np.rint(20 * RATES).astype(int).tolist()
    for key in np.ndindex(5, 5, 3, 3):
        a, b, c, d = key
        evidence = gap = 0
        for i, (p, q) in enumerate(rates):
            lo, hi = (int(j) for j in mass[i][(slice(None), *key)])
            evidence += 3 * lo + hi
            # Positive means the first source has a lower expected error.
            gap += (q - p) * (3 * lo - hi)
        advantage[key] = gap / (20 * evidence)
        choice = preference(gap) if abs(gap) >= evidence else 0
        plan[key] = [
            choice,
            preference(b - a),
            preference(d - c),
            preference(b + d - a - c),
            0,
        ]
    return plan, advantage


def groups():
    return (np.arange(32)[:, None] + [0, 8, 16, 24, 1, 17]) % 32


def report():
    z = io.load(audit.DEST, PINS[7572])
    table = audit.rerun()
    np.testing.assert_array_equal(z["actualReruns"], table)
    if not np.array_equal(z["rates"], RATES):
        raise ValueError("Changed rates")
    mass = prior_counts()
    plan, gap = rule(mass)
    return {
        "run": 7575,
        "registration": REG,
        "sources": [PINS[7572]],
        "layout": "Four old and two current checks per source, then 26 held-out pairs. Decisions only consume the two past and two recent mismatch counts.",
    }, {
        "paths": z["paths"],
        "rates": RATES,
        "groups": groups(),
        "mass": mass,
        "plan": plan,
        "advantage": gap,
        "options": np.array(OPTIONS),
        "actualReruns": table,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
