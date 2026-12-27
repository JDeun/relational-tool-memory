"""CUCKOO. What can a changed output convention reveal without an output probe?"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import prod

SIGNS = (-1, 1)
CAUSES = (1, -1, 0)
OLD = {1: 4, -1: 2, 0: 2}
NEW = {1: 1, -1: 6, 0: 1}
RHO = Q(9, 16)
FIELDS = ("X0", "X1", "t0", "t1", "t2", "J", "V0", "V1", "W0", "W1")
DENOM = 8 * 8 * 8 ** len(FIELDS)


def means(b0, b1, r, c):
    """Signed channel means in quarters, independent of the output convention."""
    v = (3 * b1, 3 * b0) if c == 1 else (0, 0)
    w = (-3 * b1, -3 * b0) if c == -1 else (0, 0)
    return b0, b1, 2 * r, 2 * r, 2 * r, 2 * c, *v, *w


def likelihood(reports, channels):
    return prod(4 + x * m for x, m in zip(reports, channels, strict=True))


def joint(reports):
    """Integer mass before applying the C prior, indexed by C and ordinary output."""
    counts = Counter()
    for b0, b1, r, c in product(SIGNS, SIGNS, SIGNS, CAUSES):
        target = b1 if r == 1 else b0
        counts[c, target] += likelihood(reports, means(b0, b1, r, c))
    return counts


def apply_prior(counts, prior, convention):
    return {
        (c, y): prior[c] * counts[c, convention * y] for c, y in product(CAUSES, SIGNS)
    }


def public(masses):
    # Any further C-only experiment is a common stochastic kernel on this
    # marginal, even if the next action depends on earlier probe responses.
    return {c: sum(masses[c, y] for y in SIGNS) for c in CAUSES}


def output(masses):
    return {y: sum(masses[c, y] for c in CAUSES) for y in SIGNS}


def choose(weights):
    return 1 if weights[1] >= weights[-1] else -1


def evaluate(weights, old, new):
    """Integrate one noisy output probe on disagreement and none otherwise."""
    result = Counter(old=weights[old], new=weights[new])
    if old != new:
        for truth, count in weights.items():
            for probe in SIGNS:
                mass = count * (16 + 9 * probe * truth)
                result["agree" if probe == new else "disagree"] += mass
    return result


def metrics(totals, total):
    old = Q(totals["old"], total)
    new = Q(totals["new"], total)
    agree = Q(totals["agree"], 32 * total)
    disagree = Q(totals["disagree"], 32 * total)
    # Divide by all events, including zero contributions from unprobed events.
    estimate = (agree - disagree) / RHO
    assert estimate == new - old
    return {
        "old_accuracy": old,
        "new_accuracy": new,
        "gain": new - old,
        "estimated_gain": estimate,
        "unbiased": estimate == new - old,
        "probe_agree": agree,
        "probe_disagree": disagree,
    }


def study():
    total = old_total = difference = observation_l1 = joint_l1 = 0
    ordinary, flipped = Counter(), Counter()
    old_bits = new_bits = 0
    for reports in product(SIGNS, repeat=len(FIELDS)):
        counts = joint(reports)
        original = output(apply_prior(counts, OLD, 1))
        old_total += sum(original.values())
        normal = apply_prior(counts, NEW, 1)
        reversed_output = apply_prior(counts, NEW, -1)
        p, q = public(normal), public(reversed_output)
        observation_l1 += abs(sum(p.values()) - sum(q.values()))
        joint_l1 += sum(abs(p[c] - q[c]) for c in CAUSES)
        target = output(normal)
        old, new = choose(original), choose(target)
        old_bits = 2 * old_bits + int(old == 1)
        new_bits = 2 * new_bits + int(new == 1)
        mass = sum(target.values())
        total += mass
        difference += mass * (old != new)
        ordinary.update(evaluate(target, old, new))
        flipped.update(evaluate(output(reversed_output), old, new))
    assert old_total == total == DENOM
    assert observation_l1 == joint_l1 == 0
    assert ordinary["new"] >= ordinary["old"]
    for name in ("old", "new"):
        assert ordinary[name] + flipped[name] == total
    for counts in (ordinary, flipped):
        assert counts["agree"] + counts["disagree"] == 32 * difference
    # Product order with -1 before +1. First observation is the high bit.
    width = 2 ** len(FIELDS) // 4
    return {
        "rules": {
            "fields": FIELDS,
            "order": "lexicographic -1 then +1, most significant bit first, 1 means +1",
            "old_hex": f"{old_bits:0{width}x}",
            "new_hex": f"{new_bits:0{width}x}",
        },
        "observation_tv": Q(observation_l1, 2 * total),
        "observation_c_tv": Q(joint_l1, 2 * total),
        "disagreement": Q(difference, total),
        "rho": RHO,
        "normal": metrics(ordinary, total),
        "flipped": metrics(flipped, total),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
