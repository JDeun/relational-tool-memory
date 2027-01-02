"""OUTHAUL: exact local correction power and collateral change on noisy inputs."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

WORDS = range(4)
LIMIT = Q(1, 20)


def channel(x, y):
    errors = (x ^ y).bit_count()
    return Q(7 ** (2 - errors), 64)


def observations(rho, rule):
    """Return joint masses of true commands and permitted observations."""
    if not 0 <= rho <= 1 or rule not in ("single", "select", "always"):
        raise ValueError("Invalid observation policy")
    cells = defaultdict(lambda: [Q(0)] * 4)
    for x, y, z in product(WORDS, repeat=3):
        ask = rule == "always" or (rule == "select" and y == 3)
        second = rho * int(y == z) + (1 - rho) * channel(x, z)
        weight = channel(x, y) * second / 4
        if weight:
            cells[y, z if ask else None][x] += weight
    if any(sum(v[i] for v in cells.values()) != Q(1, 4) for i in WORDS):
        raise ArithmeticError("Incomplete channel")
    return dict(cells)


def terms(v):
    return 4 * v[3], 4 * sum(v[:3]) / 3


def evaluate(cells, policy):
    calls = fixed = lost = initial = power = spill = Q(0)
    for obs, v in cells.items():
        p = policy.get(obs, Q(0))
        if not 0 <= p <= 1:
            raise ValueError("Invalid edit probability")
        a, b = terms(v)
        power += a * p
        spill += b * p
        y, z = obs
        if z is not None:
            calls += sum(v)
        old = y in (1, 2)
        for x, weight in enumerate(v):
            if old == (x != 0):
                initial += weight
                lost += weight * p
            else:
                fixed += weight * p
    if fixed + lost != (power + 3 * spill) / 4:
        raise ArithmeticError("Wrong edit count")
    return {
        "change11": power,
        "changeOther": spill,
        "calls": calls,
        "corrected": fixed,
        "lost": lost,
        "initial": initial,
        "revised": initial + fixed - lost,
        "withinBudget": spill <= LIMIT,
    }


def optimize(cells, budget=LIMIT):
    """Maximize conditional change at 11 subject to a bound elsewhere."""
    groups = defaultdict(list)
    lines = []
    for key, v in cells.items():
        a, b = terms(v)
        groups[a / b].append((key, b))
        lines.append((a, b))
    policy = {}
    left = budget
    for group in sorted(groups, reverse=True):
        cost = sum(b for _, b in groups[group])
        p = min(Q(1), left / cost)
        for key, _ in groups[group]:
            policy[key] = p
        left -= cost * p
    # Independent LP upper bound. The dual is piecewise linear, so a
    # minimum is at zero or one of the slope changes.
    dual = min(
        z * budget + sum(max(Q(0), a - z * b) for a, b in lines)
        for z in [Q(0), *(a / b for a, b in lines)]
    )
    result = evaluate(cells, policy)
    if result["change11"] != dual or result["changeOther"] > budget:
        raise ArithmeticError("Uncertified policy")
    return result


def coincide(rho):
    return evaluate(observations(rho, "select"), {(3, 3): Q(1)})


def deterministic(cells):
    if len(cells) > 4:
        raise ValueError("Single-read check only")
    best = Q(0)
    for decisions in product((0, 1), repeat=len(cells)):
        result = evaluate(cells, dict(zip(cells, decisions, strict=True)))
        if result["withinBudget"]:
            best = max(best, result["change11"])
    return best


def report():
    first = observations(Q(0), "single")
    l, h = coincide(Q(0)), coincide(Q(1))
    cap = (LIMIT - l["changeOther"]) / (h["changeOther"] - l["changeOther"])
    if coincide(cap)["changeOther"] != LIMIT:
        raise ArithmeticError("Wrong dependence boundary")
    rows = {}
    for rho in (Q(i, 4) for i in range(5)):
        rows[str(rho)] = {
            "confirmationOn11": coincide(rho),
            "bestSelective": optimize(observations(rho, "select")),
            "bestAlways": optimize(observations(rho, "always")),
        }
    return {
        "maxSpill": LIMIT,
        "single": optimize(first),
        "deterministicSinglePower": deterministic(first),
        "maxCopyRateForConfirmation": cap,
        "byCopyRate": rows,
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, default=str))
