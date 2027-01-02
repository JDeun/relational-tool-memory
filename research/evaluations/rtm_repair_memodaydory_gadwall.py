"""GADWALL. Safe randomization against a coupling fixed before the coin.

Let p_xy be the correction probability given both potential signals.
Every mixture of decision trees pays for the first signal with probability
at least max(p)-min(p): a difference of answers needs a nonconstant tree.
At first value x, the probability of also asking for signal two is at least
|p_x0-p_x1| by the same coupling inequality. Threshold all four entries
against ONE uniform coin, sampled independently before any signal. For
each threshold execute the resulting constant or pruned tree. Both bounds
are then equalities, so this can only improve net value under every law.

Order the coordinates by decreasing p. The threshold mixture lies in the
simplex of the five nested prefix sets. With D=1 put semantic errors in
that order and with D=0 in reverse order. This simultaneously attains the
minimum incremental hits for every prefix. Worst net gain therefore is
linear on this simplex, just like independent net gain and expected cost.
A single safety halfspace truncates it at vertices or edge intersections.
Both stages of lexicographic optimization attain an extreme point. Safety
is in expectation over the private coin, not per draw or a fitted law.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, permutations, product
from typing import NamedTuple

import rtm_repair_memodaydory_hogfish as h


def pruned(bits):
    if len(set(bits)) == 1:
        return str(bits[0])
    return "/".join(str(x) if x == y else f"{x}{y}" for x, y in (bits[:2], bits[2:]))


def chain(order):
    bits = [0] * 4
    rows = [pruned(bits)]
    for i in order:
        bits[i] = 1
        rows.append(pruned(bits))
    return tuple(rows)


@cache
def chains():
    return tuple(chain(order) for order in permutations(range(4)))


def call_bound(p, first_mass):
    return (
        max(p)
        - min(p)
        + sum(first_mass[i] * abs(p[2 * i] - p[2 * i + 1]) for i in (0, 1))
    )


class Plan(NamedTuple):
    mixture: tuple
    independent: Q
    worst: Q
    calls: Q


def single(item):
    return Plan(((item.rule, Q(1)),), item.independent, item.worst, item.calls)


def boundary(a, b):
    if a.worst * b.worst >= 0:
        raise ValueError("boundary requires a strict crossing")
    p = b.worst / (b.worst - a.worst)
    q = 1 - p
    return Plan(
        ((a.rule, p), (b.rule, q)),
        p * a.independent + q * b.independent,
        p * a.worst + q * b.worst,
        p * a.calls + q * b.calls,
    )


def choose(plans, field="independent"):
    return min(plans, key=lambda x: (-getattr(x, field), x.calls, x.mixture))


def probabilities(plan):
    # D=0 agreement order is the raw signal order 00,01,10,11.
    return tuple(
        sum(weight * h.actions(rule, 0)[i][0] for rule, weight in plan.mixture)
        for i in range(4)
    )


@cache
def level(masses, d, e):
    """All conditional allocations, one bit per allocation in each argmin set."""
    info = {}
    minima = {}
    for rule in h.RULES:
        row = h.conditional(d, masses, e, rule)
        info[rule] = row
        scores = h.outcomes(masses, d, e, rule)
        worst = min(scores)
        if Q(worst, 64 * sum(masses)) != row.worst - h.FEE * row.calls:
            raise ArithmeticError("conditional bound failed")
        minima[rule] = sum(1 << i for i, v in enumerate(scores) if v == worst)
    for seq in chains():
        shared = minima[seq[0]]
        for rule in seq[1:]:
            shared &= minima[rule]
        if not shared:
            raise ArithmeticError("nested adversary not simultaneous")
    return info


def check_selected(masses, k, errors, plan):
    """Every pair of allocations is fixed across all terms of the mixture."""
    n = sum(masses)
    den = plan.mixture[0][1].denominator
    values = []
    for d, e in enumerate(errors):
        weighted = []
        for rule, w in plan.mixture:
            if (w * den).denominator != 1:
                raise ArithmeticError("inconsistent coin")
            weighted.append((int(w * den), h.outcomes(masses, d, e, rule)))
        values.append(
            [
                sum(weight * row[i] for weight, row in weighted)
                for i in range(len(weighted[0][1]))
            ]
        )
    low = min((n - k) * u + k * v for u, v in product(*values))
    if low < 0 or Q(low, den * 64 * n * n) != plan.worst:
        raise ArithmeticError("mixed safety failed")
    return len(values[0]) * len(values[1])


def solve(masses, k, errors):
    n = sum(masses)
    rate = Q(k, n)
    rows = [level(masses, d, e) for d, e in enumerate(errors)]
    points = {
        rule: h.combine(rule, rate, [row[rule] for row in rows]) for rule in h.RULES
    }
    first = (1 - rate) * Q(sum(masses[:2]), n) + rate * Q(sum(masses[2:]), n)
    marginal = (first, 1 - first)
    singles = [single(v) for v in points.values()]
    for plan in singles:
        lower = call_bound(probabilities(plan), marginal)
        if lower > plan.calls or points[pruned(probabilities(plan))].calls != lower:
            raise ArithmeticError("pruning bound")
    safe = choose(x for x in singles if x.worst >= 0)
    cuts = {}
    crossings = 0
    vertices = set()
    for seq in chains():
        vertices.update(seq)
        for x, y in combinations(seq, 2):
            a, b = points[x], points[y]
            if (a.worst < 0 < b.worst) or (b.worst < 0 < a.worst):
                crossings += 1
                if (x, y) not in cuts:
                    mix = boundary(a, b)
                    if mix.worst != 0 or mix.calls != call_bound(
                        probabilities(mix), marginal
                    ):
                        raise ArithmeticError("non-tight threshold plan")
                    cuts[x, y] = mix
    if len(vertices) != 16:
        raise ArithmeticError("incomplete coverage")
    candidates = [single(points[r]) for r in sorted(vertices) if points[r].worst >= 0]
    if choose(candidates) != safe:
        raise ArithmeticError("pruning changed deterministic optimum")
    mixed = choose(candidates + list(cuts.values()))
    selected = {
        "independent": choose(singles),
        "maximin": choose(singles, "worst"),
        "safe_fixed": safe,
        "safe_coin": mixed,
    }
    if not (
        selected["independent"].independent
        >= mixed.independent
        >= safe.independent
        >= selected["maximin"].independent
    ):
        raise ArithmeticError("optimality ordering failed")
    checks = check_selected(masses, k, errors, mixed)
    return selected, {
        "contexts": 1,
        "rules": len(points),
        "simplexes": len(chains()),
        "vertex_visits": len(chains()) * 5,
        "edge_visits": len(chains()) * 10,
        "strict_crossings": crossings,
        "unique_cuts": len(cuts),
        "chosen_allocation_pairs": checks,
    }


def report(plan):
    return {
        "rule_weights": [[r, str(p)] for r, p in plan.mixture],
        "correction_probabilities": list(map(str, probabilities(plan))),
        "independent_net": str(plan.independent),
        "worst_net": str(plan.worst),
        "calls": str(plan.calls),
        "cost": str(h.FEE * plan.calls),
    }


def encode(counts):
    return {k: str(x) if isinstance(x, Q) else x for k, x in counts.items()}


def grid(masses):
    levels = (1, 3, 5, 7)
    policies = {}
    checked = Counter()
    totals = Counter()
    examples = {}
    for k, e0, e1 in product(levels, repeat=3):
        selected, counts = solve(masses, k, (e0, e1))
        checked.update(counts)
        best = selected["independent"]
        fixed = selected["safe_fixed"]
        mixed = selected["safe_coin"]
        for name, item in selected.items():
            row = policies.setdefault(name, Counter())
            row["positive_independent"] += int(item.independent > 0)
            row["negative_worst"] += int(item.worst < 0)
            row["opportunities_missed"] += int(
                best.independent > 0 and item.independent == 0
            )
            row["independent_forgone"] += best.independent - item.independent
            row["independent_net"] += item.independent
            row["worst_net"] += item.worst
            row["worst_loss"] += max(Q(), -item.worst)
            row["calls"] += item.calls
            row["cost"] += item.calls * h.FEE
            row["paid"] += int(item.calls > 0)
        delta = mixed.independent - fixed.independent
        totals["randomized"] += int(len(mixed.mixture) > 1)
        totals["strict_improvements"] += int(delta > 0)
        totals["extra_independent_net"] += delta
        totals["extra_calls"] += mixed.calls - fixed.calls
        totals["opportunities_recovered"] += int(
            mixed.independent > 0 == fixed.independent
        )
        for key, condition in (
            ("gain", delta > 0),
            ("remaining_gap", best.independent > mixed.independent),
            ("unsafe_independence", best.worst < 0),
        ):
            if condition and key not in examples:
                examples[key] = {
                    "drift": str(Q(k, 16)),
                    "errors": [str(Q(x, 16)) for x in (e0, e1)],
                    "plans": {name: report(plan) for name, plan in selected.items()},
                }
    checked["conditional_rule_allocations"] = sum(
        len(h.allocations(masses, e)) * len(h.RULES) * 2 for e in levels
    )
    checked["conditional_chain_checks"] = len(levels) * 2 * len(chains())
    return {
        "masses": masses,
        "checks": checked,
        "comparison": encode(totals),
        "policy_sums": {k: encode(v) for k, v in policies.items()},
        "examples": examples,
    }


def study():
    grids = [grid(m) for m in ((9, 2, 4, 1), (10, 2, 1, 3))]
    checks = Counter()
    for row in grids:
        checks.update(row["checks"])
    return {
        "study": "GADWALL",
        "cost": str(h.FEE),
        "checks": checks,
        "agreement_order": ["11", "10", "01", "00"],
        "probability_order": ["00", "01", "10", "11"],
        "grids": grids,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False, separators=(",", ":")))
