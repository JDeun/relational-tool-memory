"""RIVET. Exact single-mode corrections with isolated and joint decisions."""

import json
from math import comb
from typing import NamedTuple

DENOMINATOR = 20
# In units of 1/(4D), with q11 expressed as a numerator over D.
MARGIN = {"H": 4, "J": 8, "balanced": 6}
BITS = (2, 1)  # First and second mode, respectively.


def grid(d):
    for a in range(d + 1):
        for b in range(d - a + 1):
            for c in range(d - a - b + 1):
                yield a, b, c, d - a - b - c


def push(q, second, response):
    """Full recomputation. All input, output and action indices are 00,01,10,11."""
    p = [0] * 4
    for mass, first_bit, second_bit in zip(q[:3], (0, 1, 1), second, strict=True):
        p[2 * first_bit + second_bit] += mass
    p[response] += q[3]
    return tuple(p)


def move(p, src, dst, mass):
    r = list(p)
    r[src] -= mass
    r[dst] += mass
    return tuple(r)


def verify(p, r, src, dst, mass):
    updated = move(p, src, dst, mass)
    if updated != r:
        raise AssertionError("Incremental update differs from full recomputation")
    if sum(abs(a - b) for a, b in zip(p, r, strict=True)) != 2 * mass:
        raise AssertionError("TV differs from q11")
    restored = move(updated, dst, src, mass)
    if restored != p or move(restored, src, dst, mass) != r:
        raise AssertionError("Withdrawal or reapplication failed")


def positives(p, bit):
    return p[bit] + p[3]


class Solo(NamedTuple):
    numerator: int
    action: int


def solo(q, prefix, answer):
    """One mode's positive probability over sum(q), and its strict-majority action."""
    mass = sum(x * y for x, y in zip(q, (*prefix, answer), strict=True))
    return Solo(mass, int(2 * mass > sum(q)))


def utilities(p):
    # The correct-bit count is two for the exact action and zero for its
    # complement. Remaining cells contribute one each.
    d = sum(p)
    hits = [d + p[a] - p[3 - a] for a in range(4)]
    return {
        "H": [2 * h for h in hits],
        "J": [4 * x for x in p],
        "balanced": [hits[a] + 2 * p[a] for a in range(4)],
    }


class Decision(NamedTuple):
    action: int
    gap: int


def decisions(p):
    scores = utilities(p)
    out = {}
    for name, u in scores.items():
        a = max(range(4), key=lambda i: (u[i], scores["H"][i], scores["J"][i], -i))
        # Uniqueness and certificates concern the primary utility alone.
        out[name] = Decision(a, u[a] - max(u[i] for i in range(4) if i != a))
    return out


def change(before, after, bit):
    delta = before ^ after
    if delta == 0:
        return "none"
    if delta == 3:
        return "both"
    return "correctedOnly" if delta == bit else "otherOnly"


def counts():
    return {
        "cases": 0,
        "none": 0,
        "correctedOnly": 0,
        "otherOnly": 0,
        "both": 0,
        "certified": 0,
        "violations": 0,
    }


def record(stats, name, before, after, bit, mass):
    kind = change(before.action, after.action, bit)
    unique = before.gap > 0 and after.gap > 0
    certified = before.gap > MARGIN[name] * mass
    for key in ("all", "uniqueBoth" if unique else "tiedEither"):
        row = stats[key]
        row["cases"] += 1
        row[kind] += 1
        row["certified"] += int(certified)
        row["violations"] += int(certified and kind != "none")
    return kind, unique


def run():
    d = DENOMINATOR
    objectives = {
        name: {
            "all": counts(),
            "uniqueBoth": counts(),
            "tiedEither": counts(),
            "uniqueOtherExamples": {},
        }
        for name in MARGIN
    }
    cases = distributions = corrected = other_changed = h_other = marginal_checks = 0
    for q in grid(d):
        distributions += 1
        first_solo = [solo(q, (0, 1, 1), answer) for answer in (0, 1)]
        for second in ((0, 0, 1), (0, 1, 0)):
            second_solo = [solo(q, second, answer) for answer in (0, 1)]
            singles = [{2: first_solo[i >> 1], 1: second_solo[i & 1]} for i in range(4)]
            outputs = [push(q, second, i) for i in range(4)]
            choices = [decisions(p) for p in outputs]
            for src, p in enumerate(outputs):
                for bit in BITS:
                    if singles[src][bit].numerator != positives(p, bit):
                        raise AssertionError(
                            "Isolated probability differs from joint marginal"
                        )
                    marginal_checks += 1
                    dst = src ^ bit
                    r = outputs[dst]
                    verify(p, r, src, dst, q[3])
                    cases += 1
                    other = 3 ^ bit
                    if positives(p, other) != positives(r, other):
                        raise AssertionError("Uncorrected marginal changed")
                    other_changed += (
                        singles[src][other].action != singles[dst][other].action
                    )
                    corrected += singles[src][bit].action != singles[dst][bit].action
                    for name, stats in objectives.items():
                        before, after = choices[src][name], choices[dst][name]
                        kind, unique = record(stats, name, before, after, bit, q[3])
                        if kind not in ("otherOnly", "both"):
                            continue
                        if name == "H":
                            h_other += 1
                            if 2 * positives(p, other) != d:
                                raise AssertionError(
                                    "H changed the other bit off the half boundary"
                                )
                        examples = stats["uniqueOtherExamples"]
                        if unique and kind not in examples:
                            examples[kind] = {
                                "q": q,
                                "secondPrefix": second,
                                "responses": [src, dst],
                                "outputs": [p, r],
                                "actions": [before.action, after.action],
                                "gaps": [before.gap, after.gap],
                            }
    if distributions != comb(d + 3, 3) or cases != 16 * distributions:
        raise AssertionError("Incomplete grid")
    if other_changed:
        raise AssertionError("Uncorrected solo mode changed")
    if any(row["all"]["violations"] for row in objectives.values()):
        raise AssertionError("Invalid margin certificate")
    return {
        "experiment": "RIVET",
        "denominator": d,
        "utilityDenominator": 4 * d,
        "strictGapMultipliers": MARGIN,
        "order": ["00", "01", "10", "11"],
        "distributions": distributions,
        "cases": cases,
        "checks": {
            "incremental": cases,
            "tv": cases,
            "withdrawal": cases,
            "reapplication": cases,
            "soloMarginal": marginal_checks,
            "hOtherAtHalf": h_other,
        },
        "solo": {"correctedChanged": corrected, "otherChanged": other_changed},
        "objectives": objectives,
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
