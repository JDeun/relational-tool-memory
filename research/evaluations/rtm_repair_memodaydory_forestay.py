"""FORESTAY. Exact XOR-to-OR edits with shared two-bit observation errors.

The independent calibration sample consists of noise pairs, not output labels
from the new case. Uniform latent bits make each observation equiprobable.
The posterior on latent cells is the noise law permuted by XOR with that
observation. True posteriors enter scoring and explicitly informed bounds only.
"""

import json
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import comb

COPIES = (F(0), F(1, 2), F(1))
SIZES = (0, 4, 16, 64)
READS = ("plug", "cost1", "cost4", "oracle1", "oracle4")


def noise(r):
    """Numerators in 00,01,10,11 order with denominator equal to their sum."""
    if not 0 <= r <= 1:
        raise ValueError("Invalid copy probability")
    a, b = r.numerator, r.denominator
    return 9 * b + 3 * a, 3 * (b - a), 3 * (b - a), b + 3 * a


def histories(n, law):
    """Multinomial integer masses, omitting only impossible histories."""
    if n < 0:
        raise ValueError("Negative calibration size")
    a, b, c, d = law
    for j in range(n + 1 if b else 1):
        left = comb(n, j) * b**j
        for k in range(n - j + 1 if c else 1):
            m = n - j - k
            factor = left * comb(n - j, k) * c**k
            for h in range(m + 1):
                mass = factor * comb(m, h) * a ** (m - h) * d**h
                if mass:
                    yield (m - h, j, k, h), mass


def smooth(counts):
    """Dirichlet half-count estimate and product of those exact marginals."""
    joint = tuple(2 * v + 1 for v in counts)
    a, b, c, d = joint
    independent = (
        (a + b) * (a + c),
        (a + b) * (b + d),
        (c + d) * (a + c),
        (c + d) * (b + d),
    )
    return joint, independent


def permute(table, obs):
    return tuple(table[obs ^ i] for i in range(4))


def revision(a, q00, q11, total, c):
    """Switch iff loss(keep)-loss(switch)>0. At equality retain a."""
    same = total - q00 if a else q00
    return a ^ int((1 + c) * q11 > 2 * same)


def actions(table, obs):
    # Latent 00 and 11 are respectively noise cells obs and obs XOR 11.
    total = sum(table)
    p00, p11 = table[obs], table[obs ^ 3]
    before = int(2 * (p00 + p11) <= total)
    plug = int(2 * p00 <= total)
    return (
        before,
        plug,
        revision(before, p00, p11, total, 1),
        revision(before, p00, p11, total, 4),
    )


def _actual_loss(new, old, true, c):
    """Evaluate both possible answers independently of the threshold formula."""
    error = true[0] if new else sum(true[1:])
    penalty = sum(true[:3]) if new != old else c * true[3]
    return error + penalty


def _oracle(old, true, c):
    keep = _actual_loss(old, old, true, c)
    switch = _actual_loss(1 - old, old, true, c)
    selected = old ^ int(switch < keep)
    if selected != revision(old, true[0], true[3], sum(true), c):
        raise ArithmeticError("Invalid cost threshold")
    return selected


def _changes(row, old, new, true, mass):
    q00, q01, q10, q11 = true
    positive = q01 + q10
    row["afterOR"] += mass * ((positive + q11) if new else q00)
    if old == new:
        row["bothOR"] += mass * ((positive + q11) if new else q00)
        row["M"] += mass * q11
    else:
        row["F"] += mass * (q00 + positive)
        row["fixed11"] += mass * (q11 if new else 0)
        row["lost11"] += mass * (0 if new else q11)
        row["fixedOutside"] += mass * (positive if new else q00)
        row["lostOutside"] += mass * (q00 if new else positive)
    for c in (1, 4):
        row[f"loss{c}"] += mass * _actual_loss(new, old, true, c)


def _metrics(histogram, law, denominator, scale, brier):
    # Each histogram entry groups histories that choose identical edits for
    # a given observation. Keep the original answer even for the oracle.
    totals = {name: Counter() for name in READS}
    before_xor = before_or = lost_on_raise = fixed_on_raise = 0
    for (obs, old, plug, one, four), mass in histogram.items():
        true = permute(law, obs)
        before_xor += mass * (true[1] + true[2] if old else true[0] + true[3])
        before_or += mass * (sum(true[1:]) if old else true[0])
        new_answers = (plug, one, four, _oracle(old, true, 1), _oracle(old, true, 4))
        for name, new in zip(READS, new_answers, strict=True):
            _changes(totals[name], old, new, true, mass)
        if one != four:
            lost_on_raise += mass * (sum(true[1:]) if one else true[0])
            fixed_on_raise += mass * (sum(true[1:]) if four else true[0])
    if sum(histogram.values()) * sum(law) != denominator:
        raise ArithmeticError("History mass changed")
    if (
        totals["cost4"]["afterOR"] - totals["cost1"]["afterOR"]
        != fixed_on_raise - lost_on_raise
    ):
        raise ArithmeticError("Unpaired final accuracy comparison")
    for row in totals.values():
        if row["bothOR"] + row["fixed11"] + row["fixedOutside"] != row["afterOR"]:
            raise ArithmeticError("Incorrect corrections")
        if row["bothOR"] + row["lost11"] + row["lostOutside"] != before_or:
            raise ArithmeticError("Incorrect losses")
        for c in (1, 4):
            counted = denominator - row["afterOR"] + row["F"] + c * row["M"]
            if counted != row[f"loss{c}"] or counted < totals[f"oracle{c}"][f"loss{c}"]:
                raise ArithmeticError("Inconsistent loss or oracle bound")
    scores = {
        "brier11": F(brier, denominator * scale**2),
        "beforeXOR": F(before_xor, denominator),
        "beforeOR": F(before_or, denominator),
        "lostRaisingCost": F(lost_on_raise, denominator),
        "fixedRaisingCost": F(fixed_on_raise, denominator),
    }
    fields = (
        "afterOR",
        "bothOR",
        "M",
        "F",
        "fixed11",
        "lost11",
        "fixedOutside",
        "lostOutside",
        "loss1",
        "loss4",
    )
    scores.update(
        {
            name: {key: F(row[key], denominator) for key in fields}
            for name, row in totals.items()
        }
    )
    return scores


def study(n, r):
    law = noise(r)
    total = sum(law)
    histograms = {"joint": Counter(), "product": Counter(), "direct": Counter()}
    brier = Counter()
    scale = 2 * n + 4
    scales = {"joint": scale, "product": scale**2, "direct": total}
    history_mass = total**n

    def add(name, table, mass):
        denom = scales[name]
        if sum(table) != denom:
            raise ArithmeticError("Wrong posterior denominator")
        for obs in range(4):
            q11 = table[obs ^ 3]
            true11 = law[obs ^ 3]
            # Conditional squared error for a binary event, not squared
            # distance between the estimated and true posterior means.
            brier[name] += mass * (
                true11 * (denom - q11) ** 2 + (total - true11) * q11**2
            )
            histograms[name][(obs, *actions(table, obs))] += mass

    for counts, mass in histories(n, law):
        joint, independent = smooth(counts)
        add("joint", joint, mass)
        add("product", independent, mass)
    add("direct", law, history_mass)
    denominator = 4 * total * history_mass
    methods = {
        name: _metrics(hist, law, denominator, scales[name], brier[name])
        for name, hist in histograms.items()
    }
    direct = methods["direct"]
    if any(
        m["brier11"] < direct["brier11"]
        or m["plug"]["afterOR"] > direct["plug"]["afterOR"]
        for m in methods.values()
    ):
        raise ArithmeticError("A learned rule beats a true posterior optimum")
    joint, independent = methods["joint"], methods["product"]
    brier_gain = independent["brier11"] - joint["brier11"]
    hit_gain = joint["plug"]["afterOR"] - independent["plug"]["afterOR"]
    return {
        "methods": methods,
        "brierReduction": brier_gain,
        "afterORGain": hit_gain,
        "bothStrict": brier_gain > 0 and hit_gain > 0,
        "netLossRaisingCost": {
            name: m["lostRaisingCost"] - m["fixedRaisingCost"]
            for name, m in methods.items()
        },
    }


def _public(value):
    if isinstance(value, F):
        return float(value)
    if isinstance(value, dict):
        return {key: _public(item) for key, item in value.items()}
    return value


def report():
    grid = {str(r): {str(n): study(n, r) for n in SIZES} for r in COPIES}
    return _public(
        {
            "byCopy": grid,
            "fullCopy64BothStrict": grid["1"]["64"]["bothStrict"],
            "independent64BothStrict": grid["0"]["64"]["bothStrict"],
            "everNetLossRaisingCost": {
                name: any(
                    grid[str(r)][str(n)]["netLossRaisingCost"][name] > 0
                    for r, n in product(COPIES, SIZES)
                )
                for name in ("joint", "product", "direct")
            },
        }
    )


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
