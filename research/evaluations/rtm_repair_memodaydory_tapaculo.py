"""TAPACULO. Fisher information for local designs with known channel correlations."""

import json
from fractions import Fraction as Q
from itertools import permutations, product
from math import prod

SIGNS = (-1, 1)
ORDERS = tuple(permutations((1, -1, 0)))
KINDS = (0, 1, 2)
BUDGET = 24576
RATES = (Q(1, 4), Q(1, 2))
CHANNELS = ((Q(9, 16), Q(9, 16)), (Q(9, 16), Q(9, 32)), (Q(1, 4), Q(1, 4)))


def likelihoods(rho, kinds, unknown=False):
    """Likelihood of each report string given each order, integrating one shared R."""
    a, b = rho.as_integer_ratio()
    relations = SIGNS if unknown else (1,)
    denominator = len(relations) * (2 * b) ** len(kinds)
    table = {}
    for reports in product(SIGNS, repeat=len(kinds)):
        table[reports] = tuple(
            sum(
                prod(b + a * x * r * z[j] for x, j in zip(reports, kinds, strict=True))
                for r in relations
            )
            for z in ORDERS
        )
    assert all(
        sum(column) == denominator for column in zip(*table.values(), strict=True)
    )
    return table, denominator


def information(old, current, h):
    """Add (dP/dh)^2 / P over new reports, grouping by old reports."""
    prior, d0 = old
    recent, d1 = current
    n = len(ORDERS)
    den = d0 * d1 * n**2
    u, v = h.as_integer_ratio()
    contributions = {}
    for history, left in prior.items():
        total = 0
        info = Q(0)
        for right in recent.values():
            # Redrawing uniformly includes the chance of the same order again.
            kept = n * sum(x * y for x, y in zip(left, right, strict=True))
            fresh = sum(left) * sum(right)
            derivative = fresh - kept
            mixed = v * kept + u * derivative
            total += mixed
            if mixed:
                info += Q(v * derivative**2, den * mixed)
            else:
                assert derivative == 0
        assert total * n * d0 == v * den * sum(left)
        contributions[history] = info
    return contributions


def choose(by_kind):
    """History probabilities are independent of h and already in each contribution."""
    actions = {}
    best = Q(0)
    for history in by_kind[0]:
        kind = max(KINDS, key=lambda j: by_kind[j][history])
        actions["".join("+" if x > 0 else "-" for x in history)] = kind
        best += by_kind[kind][history]
    return best, actions


def metrics(events, info):
    devices = BUDGET // events
    return {
        "events": events,
        "devices": devices,
        "per_device": info,
        "per_event": info / events,
        "total": devices * info,
    }


def compare(rho0, rho1, h):
    one = likelihoods(rho0, (0,))
    three = likelihoods(rho0, KINDS)
    options = [likelihoods(rho1, (j,)) for j in KINDS]

    def joint(old, current):
        return sum(information(old, current, h).values(), Q(0))

    candidates = [information(three, option, h) for option in options]
    fixed = sum(candidates[0].values(), Q(0))
    assert all(sum(row.values()) == fixed for row in candidates)
    adaptive, actions = choose(candidates)
    assert adaptive >= fixed
    designs = {
        "same": metrics(2, joint(one, options[0])),
        "other": metrics(2, joint(one, options[1])),
        "fixed": metrics(4, fixed),
        "adaptive": metrics(4, adaptive),
        "forced": metrics(6, joint(three, likelihoods(rho1, KINDS))),
        "unknown": metrics(6, joint(three, likelihoods(rho1, KINDS, unknown=True))),
    }
    threshold = max(designs[k]["per_event"] for k in ("same", "unknown"))
    return {
        "rho0": rho0,
        "rho1": rho1,
        "h": h,
        "actions": actions,
        "designs": designs,
        "above_both": sorted(
            k for k, v in designs.items() if v["per_event"] > threshold
        ),
    }


def study():
    rows = [compare(a, b, h) for a, b in CHANNELS for h in RATES]
    return {
        "budget": BUDGET,
        "rows": rows,
        "recommend": sorted(
            set.intersection(*(set(row["above_both"]) for row in rows))
        ),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
