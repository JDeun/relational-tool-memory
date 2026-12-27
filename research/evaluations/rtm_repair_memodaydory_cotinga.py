"""COTINGA. One noisy check under rectangular independent calibration errors.

For a fixed response table and fixed baseline sign, each hit indicator
averages against products of Bernoulli probabilities. Those products
contain each uncertain parameter only once. Subtracting the baseline
accuracy and fixed fee preserves separate affinity. Minimizing one
coordinate at a time therefore attains a minimum at a vertex. Only one
sensor can be used by a rule. The two parallel noise shifts below cover
both endpoints for every rule, not a shared-error assumption.

All gains are relative to the center's frozen no-call decision evaluated
in the same world. Means weight the grid centers equally. A worst-case
mean averages individual policy minima, not a single shared perturbation.
Action order is stop, source, A, B. Within an action prefer lexicographically
smaller decisions (negative first, response 0 before response 1).
"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product

S = 16
DEN = S**6
FEE = DEN // 64
ERRORS = (1, 2, 2)
NAMES = ("stop", "source", "A", "B")
BITS = (0, 1)
RULES = ((0, (0,)), (0, (1,))) + tuple(
    (a, y) for a in (1, 2, 3) for y in product(BITS, repeat=2)
)
LATENT = tuple(product(BITS, repeat=5))


def marginals(point):
    """Mass of Y=1, and joint masses with the measured bit equal to 1."""
    q, a, b, u, v = point
    left = (S - a) * u + a * v
    right = (S - b) * u + b * v
    return (
        ((S - q) * left + q * right) * S**2,
        (
            q * right * S**2,
            a * ((S - q) * S * v + q * right) * S,
            b * ((S - q) * left + q * S * v) * S,
        ),
    )


def scores(point, errors):
    """Expected net values in units of 1/16^6. All 14 decision rules."""
    positive, joint = marginals(point)
    pos = positive * S
    neg = DEN - pos
    out = [neg, pos]
    for k, error in enumerate(errors):
        observed = error * S**5 + (S - 2 * error) * point[k] * S**4
        yes = positive * error + (S - 2 * error) * joint[k]
        same = neg - observed + 2 * yes
        out.extend((neg - FEE, same - FEE, DEN - same - FEE, pos - FEE))
    return tuple(out)


def worlds(point, coupling=None):
    """Keep B and both finishing bits independent in the dependence example."""
    q, a, b, u, v = point
    for bits in LATENT:
        source, left, right, off, on = bits
        mass = (b if right else S - b) * (u if off else S - u) * (v if on else S - v)
        mass *= q if source else S - q
        if coupling is None:
            mass *= a if left else S - a
        else:
            if a != S // 2 or q != S // 2:
                raise ValueError("balanced source and A required")
            mass *= S * (left == (source ^ coupling))
        yield bits[:3], (off, on)[right if source else left], mass


def expand(point, errors, coupling=None):
    """Separate latent expansion including both possible physical errors."""
    raw = [0, 0]
    tables = [[0] * 4 for _ in errors]
    for bits, y, mass in worlds(point, coupling):
        raw[y] += mass * S
        for k, bit in enumerate(bits):
            tables[k][2 * bit + y] += mass * (S - errors[k])
            tables[k][2 * (1 - bit) + y] += mass * errors[k]
    assert sum(raw) == DEN and all(sum(table) == DEN for table in tables)
    return tuple(
        raw[decision[0]]
        if not action
        else tables[action - 1][decision[0]] + tables[action - 1][2 + decision[1]] - FEE
        for action, decision in RULES
    )


def best(values, allowed=None):
    return max(
        range(len(values)) if allowed is None else allowed, key=values.__getitem__
    )


def describe(j):
    action, answers = RULES[j]
    return {
        "action": NAMES[action],
        "decisions": answers,
        "cost": Q(FEE if action else 0, DEN),
    }


def audit(point):
    base = scores(point, ERRORS)
    assert base == expand(point, ERRORS)
    freeze = int(base[1] > base[0])
    center = tuple(v - base[freeze] for v in base)
    worst = list(center)
    witness = [None] * len(RULES)
    for offsets in product((-1, 1), repeat=6):
        vertex = tuple(x + d for x, d in zip(point, offsets[:5], strict=True))
        errors = tuple(e + offsets[-1] for e in ERRORS)
        net = scores(vertex, errors)
        assert net == expand(vertex, errors)
        for i, value in enumerate(net):
            gain = value - net[freeze]
            if gain < worst[i]:
                worst[i] = gain
                witness[i] = (vertex, errors)
    chosen = {
        "central": best(center),
        "maximin": best(worst),
        "safe_central": best(center, [i for i, gain in enumerate(worst) if gain >= 0]),
    }
    assert center[freeze] == worst[freeze] == 0
    assert 0 <= worst[chosen["maximin"]] <= center[chosen["central"]]
    assert 0 <= worst[chosen["safe_central"]]
    assert center[chosen["maximin"]] <= center[chosen["safe_central"]]
    return freeze, center, worst, chosen, witness


def summarize(records, name):
    calls = Counter()
    central = []
    minima = []
    gaps = []
    losses = []
    for point, (baseline, center, worst, choices, witness) in records:
        i = choices[name]
        calls[NAMES[RULES[i][0]]] += 1
        central.append(center[i])
        minima.append(worst[i])
        gaps.append(max(center) - center[i])
        if worst[i] < 0:
            vertex, errors = witness[i]
            losses.append(
                {
                    "center_numerators": point,
                    "choice": describe(i),
                    "baseline": baseline,
                    "center_gain": Q(center[i], DEN),
                    "worst_gain": Q(worst[i], DEN),
                    "vertex_numerators": vertex,
                    "error_numerators": errors,
                }
            )
    n = len(records)
    return {
        "actions": dict(calls),
        "mean_calls": Q(n - calls["stop"], n),
        "mean_cost": Q(n - calls["stop"], 64 * n),
        "mean_center_gain": Q(sum(central), n * DEN),
        "mean_minimum_gain": Q(sum(minima), n * DEN),
        "mean_missed_gain": Q(sum(gaps), n * DEN),
        "positive_at_center": sum(g > 0 for g in central),
        "strict_improvement_guaranteed": sum(g > 0 for g in minima),
        "missed_some_center_gain": sum(g > 0 for g in gaps),
        "missed_all_positive_center_gain": sum(
            g > 0 and c == 0 for g, c in zip(gaps, central, strict=True)
        ),
        "loss_possible": len(losses),
        "minimum_gain": Q(min(minima), DEN),
        "loss_witnesses": losses,
    }


def dependence():
    """Same five marginals, changing only the coupling of source with A."""
    point = (8, 8, 8, 2, 14)
    independent = best(scores(point, ERRORS))
    cases = {}
    for name, link in (
        ("independent", None),
        ("A_equals_source", 0),
        ("A_opposes_source", 1),
    ):
        law = expand(point, ERRORS, link)
        selected = best(law)
        cases[name] = {
            "positive_probability": Q(law[1], DEN),
            "optimal": describe(selected),
            "optimal_net": Q(law[selected], DEN),
            "assumed_independent_net": Q(law[independent], DEN),
            "opportunity_loss": Q(law[selected] - law[independent], DEN),
        }
    assert cases["A_equals_source"]["optimal"] != cases["A_opposes_source"]["optimal"]
    return {"marginal_numerators": point, "worlds": cases}


def main():
    records = []
    for q, a, b in product((2, 6, 10, 14), repeat=3):
        for u, v in ((2, 14), (14, 2), (4, 8), (8, 12)):
            point = (q, a, b, u, v)
            records.append((point, audit(point)))
    assert len(records) == 256
    report = {
        "scope": __doc__,
        "probability_denominator": S,
        "center_error_numerators": ERRORS,
        "radius": Q(1, S),
        "price": Q(FEE, DEN),
        "centers": len(records),
        "rules": len(RULES),
        "vertices_per_active_rule": 64,
        "checked_rule_values_including_centers": len(records) * 65 * len(RULES),
        "strict_center_opportunities": sum(max(row[1]) > 0 for _, row in records),
        "policies": {
            name: summarize(records, name)
            for name in ("central", "maximin", "safe_central")
        },
        "dependence": dependence(),
    }
    print(
        json.dumps(
            report, default=str, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
