"""ANHINGA. Exact choice of a single observation before reading the device.

All integers in Point are numerators, with denominators 4 for the four
field probabilities, 8 for q and 16 for the conditional inspection rates.
The independent reference enumerates the five latent bits and both reports
for every test. Ties predict zero and prefer stop, source, A, then B.
"""

import json
from collections import Counter
from itertools import product
from typing import NamedTuple

RATES = ((1, 15), (15, 1), (6, 10), (10, 6), (3, 9), (13, 6))
ACTIONS = ("stop", "source", "A", "B")
M = 64
C = M * M
D = 4**4 * 8 * 16
PRICE = D // 64


class Point(NamedTuple):
    a: int
    b: int
    u: int
    v: int
    q: int
    s0: int
    s1: int


class Choice(NamedTuple):
    action: int
    bits: tuple[int, int]


def worlds(p):
    """Count integer joint masses [test][reply][answer] without moment formulas."""
    tables = [[[0, 0], [0, 0]] for _ in range(3)]
    for a, b, u, v, r in product(range(2), repeat=5):
        mass = (
            (p.a if a else 4 - p.a)
            * (p.b if b else 4 - p.b)
            * (p.u if u else 4 - p.u)
            * (p.v if v else 4 - p.v)
            * (p.q if r else 8 - p.q)
        )
        if not mass:
            continue
        selected = b if r else a
        y = v if selected else u
        for t, one in zip(
            tables, (p.s1 if r else p.s0, 14 if a else 2, 14 if b else 2), strict=True
        ):
            t[0][y] += mass * (16 - one)
            t[1][y] += mass * one
    return tables


def payoff(tables, choice):
    """Score a fixed decision rule on the actual channel, even after a wrong prior."""
    t = tables[choice.action - 1 if choice.action else 0]
    return t[0][choice.bits[0]] + t[1][choice.bits[1]] - PRICE * bool(choice.action)


def reference(tables):
    t = tables[0]
    pos = t[0][1] + t[1][1]
    bit = int(2 * pos > D)
    rules = [Choice(0, (bit, bit))]
    rules.extend(
        Choice(i, (int(t[0][1] > t[0][0]), int(t[1][1] > t[1][0])))
        for i, t in enumerate(tables, 1)
    )
    values = [payoff(tables, r) for r in rules]
    return rules, values, values.index(max(values))


def mean(p):
    """E[Y] scaled by M for sign-coded Y."""
    return 32 * (p.u - 2) + (p.v - p.u) * ((8 - p.q) * p.a + p.q * p.b)


def factors(p):
    """(M times E[Z], C times Cov(Y,Z)) with sign-coded Z.

    Source covariance is 4(v-u)(b-a)(s1-s0)q(1-q) in probability units.
    For A it is 4(v-u)(1-q)a(1-a)(1-2e), with e=1/8.
    """
    d = p.v - p.u
    h = 8 - p.q
    return (
        (h * p.s0 + p.q * p.s1 - 64, d * (p.b - p.a) * (p.s1 - p.s0) * p.q * h),
        (24 * (p.a - 2), 24 * d * h * p.a * (4 - p.a)),
        (24 * (p.b - 2), 24 * d * p.q * p.b * (4 - p.b)),
    )


def active_value(m, cross):
    return D // 2 + (D // (2 * C)) * max(abs(m) * M, abs(cross)) - PRICE


def decide(m, cross):
    return (int(M * m - cross > 0), int(M * m + cross > 0))


def prune(p):
    """Return policy, tests bounded out and tests still evaluated.

    The shortcut returns only a decision, not an exact probability. No
    command probability is read in the endpoint shortcut. Else each bound
    still needs both the absolute product and the covariance magnitude.
    """
    if (p.u > 2) == (p.v > 2):
        bit = int(p.u > 2)
        return Choice(0, (bit, bit)), (), ()
    m = mean(p)
    best = D // 2 + abs(m) * (D // (2 * M))
    bit = int(m > 0)
    winner = best_cross = 0
    skipped = []
    evaluated = []
    for i, (ez, cov) in enumerate(factors(p), 1):
        product_mean = m * ez
        upper = abs(product_mean) + abs(cov)
        if active_value(m, upper) <= best:
            skipped.append(i)
            continue
        evaluated.append(i)
        cross = product_mean + cov
        value = active_value(m, cross)
        if value > best:
            best = value
            winner, best_cross = i, cross
    bits = decide(m, best_cross) if winner else (bit, bit)
    return Choice(winner, bits), tuple(skipped), tuple(evaluated)


def verify(p, tables, rules, values):
    """Check all actions, even those bypassed by the optimized choice."""
    m = mean(p)
    if (
        values[0] != D // 2 + abs(m) * (D // (2 * M))
        or rules[0].bits != (int(m > 0),) * 2
    ):
        raise ArithmeticError("stop mismatch")
    ties = 0
    for i, (t, (ez, cov)) in enumerate(zip(tables, factors(p), strict=True), 1):
        neg, pos = t
        y0 = neg[1] - neg[0]
        y1 = pos[1] - pos[0]
        cross = m * ez + cov
        if (
            sum(neg) + sum(pos) != D
            or (y0 + y1) * M != m * D
            or (sum(pos) - sum(neg)) * M != ez * D
            or (y1 - y0) * C != cross * D
            or active_value(m, cross) != values[i]
            or active_value(m, abs(m * ez) + abs(cov)) < values[i]
            or decide(m, cross) != rules[i].bits
        ):
            raise ArithmeticError("branch mismatch")
        ties += (y0 == 0) + (y1 == 0)
    return ties


def compare(p):
    tables = worlds(p)
    rules, values, best = reference(tables)
    ties = verify(p, tables, rules, values)
    choice, skipped, evaluated = prune(p)
    if choice != rules[best] or payoff(tables, choice) != values[best]:
        raise ArithmeticError("choice mismatch")
    flat = not skipped and not evaluated
    if any(values[i] > max(values[:i]) for i in skipped):
        raise ArithmeticError("skipped an improving candidate")
    if flat and best:
        raise ArithmeticError("constant decision bought a test")
    m = mean(p)
    stats = {
        "points": 1,
        "zeroMean": int(m == 0),
        "tieReports": ties,
        "topActionTies": int(values.count(values[best]) > 1),
        "flatPoints": int(flat),
        "flatSkips": 3 * int(flat),
        "bounds": 3 * int(not flat),
        "boundSkips": len(skipped),
        "evaluated": len(evaluated),
        "replyTables": int(choice.action != 0),
        "sourceBeatsStop": int(values[1] > values[0]),
        "sourceStrictBest": int(values[1] > max(values[0], values[2], values[3])),
        "sourceGainUnits": max(0, values[1] - values[0]),
        "gainUnits": values[best] - values[0],
        "utilityUnits": values[best],
        "betterThanStop": int(best != 0),
    }
    for i, name in enumerate(ACTIONS):
        stats["choose_" + name] = int(best == i)
        if i:
            stats["bounded_" + name] = int(i in skipped)
    # Each mistaken model selects its own action and mapping from potential
    # replies. Only the true distribution is used to measure their losses.
    for key, (s0, s1) in (
        ("fixed", (1, 15)),
        ("direction", (16 - p.s0, 16 - p.s1) if p.s0 > p.s1 else (p.s0, p.s1)),
    ):
        wrong, _, _ = prune(p._replace(s0=s0, s1=s1))
        value = payoff(tables, wrong)
        if value > values[best]:
            raise ArithmeticError("misspecified rule beats the oracle")
        stats[key + "ChooseSource"] = int(wrong.action == 1)
        stats[key + "RegretPoints"] = int(value < values[best])
        stats[key + "RegretUnits"] = values[best] - value
        stats[key + "BelowStop"] = int(value < values[0])
        stats[key + "LossBelowStopUnits"] = max(0, values[0] - value)
    return stats


def study():
    groups = {name: Counter() for name in ("all", "zeroMean", "asymmetric", "negative")}
    channels = {}
    for s0, s1 in RATES:
        panel = Counter()
        for row in product(range(5), range(5), range(5), range(5), (1, 3, 4, 5, 7)):
            stats = compare(Point(*row, s0, s1))
            panel.update(stats)
            if stats["zeroMean"]:
                groups["zeroMean"].update(stats)
        channels[f"{s0}/{s1}"] = dict(panel)
        groups["all"].update(panel)
        if s0 + s1 != 16:
            groups["asymmetric"].update(panel)
        if s0 > s1:
            groups["negative"].update(panel)
    total = groups["all"]
    if (
        total["points"] != 18750
        or total["flatSkips"] + total["bounds"] != 3 * total["points"]
        or total["evaluated"] + total["boundSkips"] != total["bounds"]
    ):
        raise ArithmeticError("incomplete search")
    return {
        "summary": dict(total),
        "panels": {k: dict(v) for k, v in groups.items() if k != "all"},
        "channels": channels,
        "verification": {
            "actions": 4 * total["points"],
            "reports": 6 * total["points"],
            "mismatches": 0,
        },
        "unitDenominator": D,
        "priceUnits": PRICE,
        "notes": [
            "Units are summed expected payoffs with denominator 32768, not observations.",
            "Channel labels give the two numerators in sixteenths for R=0 and R=1.",
            "fixed assumes (1,15)/16. direction complements negative channels only.",
            "flatSkips and boundSkips count test valuations avoided. Each bound still forms a product and covariance. No timing or memory claim.",
            "replyTables counts the single final response map for each purchased test. Audits do evaluate every report.",
            "The flat shortcut preserves actions and replies. Its reported value uses the independent reference.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
