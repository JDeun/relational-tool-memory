"""HELIX. Stop, repeat or switch after a paid controlled error observation."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb, lcm, prod
from typing import NamedTuple

import rtm_repair_memodaydory_davis as d
import rtm_repair_memodaydory_deneb as den

PLANS = ("zero", "one", "same", "new")
METHODS = (*PLANS, "precommit", "adaptive")


def paths(noise, sigma):
    """Ordered E1,E2 probabilities at p=1/2. The observed F bits are ancillary."""
    flip = Q(1 - sigma, 2)
    q = noise + (1 - 2 * noise) * flip
    p = (1 - q, q)
    new = tuple(a * b for a, b in product(p, repeat=2))
    r = noise * (1 - noise)
    same = (1 - q - r, r, r, q - r)
    counts = den.forced(noise, sigma, Q(1, 2))
    if (same[0], same[1] + same[2], same[3]) != tuple(
        x + y for x, y in zip(counts[:3], counts[3:], strict=True)
    ):
        raise ArithmeticError("ordered pair disagrees with error counts")
    for law in (same, new):
        if min(law) < 0 or (sum(law[:2]), sum(law[2:])) != p:
            raise ArithmeticError("first-error marginal")
    return same, new


def total(rows):
    return tuple(map(sum, zip(*rows, strict=True)))


class Plan(NamedTuple):
    # Payoffs are scaled by 128, terminal choice masses are unscaled.
    H: int
    J: int
    checks: int
    net: int
    zero: int
    one: int
    same: int
    new: int


def leaf(kind, labels, forms, moments, choice):
    """Prices include all verification events and any final natural-tool check."""
    n, a, g, b, c = moments
    values = [u * n + v * a + w * g + x * b + y * c for u, v, w, x, y in forms]
    idx = den.choose(values)
    h, j, checks, net = d.scores(kind, labels[idx], moments)
    if net != values[idx]:
        raise ArithmeticError("policy coefficient")
    paid = (0, 1, 2, 2)[choice]
    return Plan(
        h, j, checks, net - paid * n, *(n if choice == i else 0 for i in range(4))
    )


def combine(plans):
    return Plan(*total(plans))


def best(plans):
    return max(plans, key=lambda v: v.net)


def optimize(zero, choices):
    """choices[e] lists stop, same and new after E1=e, each including E1 cost."""
    fixed = [zero] + [combine(items) for items in zip(*choices, strict=True)]
    committed = best(fixed)
    adaptive = best([zero, combine([best(items) for items in choices])])
    if adaptive.net < committed.net:
        raise ArithmeticError("invalid adaptation")
    return (*fixed, committed, adaptive)


def decide(kind, labels, forms, prior, same, new):
    zero = leaf(kind, labels, forms, prior, 0)
    choices = []
    for i in (0, 2):
        a, b = same[i : i + 2], new[i : i + 2]
        first = total(a)
        if first != total(b):
            raise ArithmeticError("second check leaked to first")
        choices.append(
            (
                leaf(kind, labels, forms, first, 1),
                combine([leaf(kind, labels, forms, m, 2) for m in a]),
                combine([leaf(kind, labels, forms, m, 3) for m in b]),
            )
        )
    return optimize(zero, choices)


def describe(plan, mass):
    if sum(plan[4:]) != mass:
        raise ArithmeticError("terminal mass")
    paid = plan.one + 2 * (plan.same + plan.new)
    if 2 * plan.net != plan.H + plan.J - 2 * (paid + plan.checks // 128):
        raise ArithmeticError("accounting")
    return {
        "H": Q(plan.H, 128 * mass),
        "J": Q(plan.J, 128 * mass),
        "checks": Q(plan.checks, 128 * mass),
        "net": Q(plan.net, 128 * mass),
        "verification": Q(paid, mass),
        "before_verification_cost": Q(plan.net + paid, 128 * mass),
        "probabilities": {k: Q(v, mass) for k, v in zip(PLANS, plan[4:], strict=True)},
    }


def summarize(rows, mass):
    result = {
        key: describe(combine(items), mass)
        for key, items in zip(METHODS, zip(*rows, strict=True), strict=True)
    }
    fixed = max(PLANS, key=lambda key: result[key]["net"])
    pre = result["precommit"]["net"]
    adapt = result["adaptive"]["net"]
    if not adapt >= pre >= result[fixed]["net"]:
        raise ArithmeticError("policy ordering")
    return {
        **result,
        "best_fixed": fixed,
        "adaptive_minus_precommit": adapt - pre,
        "precommit_minus_best_fixed": pre - result[fixed]["net"],
        "adaptive_minus_zero": adapt - result["zero"]["net"],
    }


def study():
    grid = list(product(d.NOISE, d.EDGE, (-1, 0, 1)))
    laws = [(d.histogram(d.ep.law(e, p, t)), *paths(e, t)) for e, p, t in grid]
    scale = lcm(*(v.denominator for block in laws for row in block for v in row))
    blocks = [
        tuple(tuple(int(x * scale) for x in row) for row in block) for block in laws
    ]
    natural = [block[0] for block in blocks]
    moments = [d.mix(row, d.ROWS) for row in natural]
    kernels = [tuple(zip(*(block[i] for block in blocks), strict=True)) for i in (1, 2)]
    basis = [tuple(int(i == j) for i in range(5)) for j in range(5)]
    labels = {k: d.labels(k) for k in den.KINDS}
    forms = {
        k: [tuple(d.scores(k, name, m)[-1] for m in basis) for name in names]
        for k, names in labels.items()
    }
    rows = {k: [] for k in den.KINDS}
    n = 8
    for sample, _, mult in d.histories(n):
        weights = [mult * prod(row[i] for i in sample) for row in natural]
        prior = tuple(scale * x for x in d.mix(weights, moments))
        outcomes = [
            [den.branch(weights, law, moments) for law in kernel] for kernel in kernels
        ]
        if any(total(group) != prior for group in outcomes):
            raise ArithmeticError("posterior mass")
        for k in den.KINDS:
            rows[k].append(decide(k, labels[k], forms[k], prior, *outcomes))
    if len(rows["F"]) != comb(n + 5, 5):
        raise ArithmeticError("missing history")
    return {
        "study": "HELIX",
        "n": n,
        "histograms": len(rows["F"]),
        "hypotheses": len(laws),
        "tie_order": PLANS,
        "cost": "1/128 for each verification event or final natural-tool check",
        "units": "verification counts paid events, checks counts final probes. Probabilities are unconditional terminal masses for zero, one, two on the same tool, two on distinct tools.",
        "rows": [
            {"kind": k, **summarize(rows[k], len(grid) * scale ** (n + 2))}
            for k in den.KINDS
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
