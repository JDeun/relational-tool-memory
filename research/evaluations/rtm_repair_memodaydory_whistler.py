"""WHISTLER. Exact two-purchase identification under copy-flag drift."""

import json
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product

LAWS = ("H", "L", "C")  # also resolves terminal classification ties
PRIOR = (Q(1, 3),) * 3
COPY = Q(8, 15)
COST = {"flag": Q(1, 64), "split": Q(2, 64)}
ERRORS = (Q(0), Q(1, 8), Q(1, 4), Q(1, 2))
MENUS = {"stop": (), "flag": ("flag",), "split": ("split",), "both": ("flag", "split")}


def ordinary(law, a, b):
    """Marginalize the unknown sign and the shared result of a dependent pair."""
    magnitude = Q(3, 4) if law == "H" else Q(1, 4)
    shared = Q(0) if law == "H" else COPY
    return sum(
        (1 + a * t) / 4 * (shared * (a == b) + (1 - shared) * (1 + b * t) / 2)
        for t in (magnitude, -magnitude)
    )


def likelihood(action, noise):
    if action == "flag":
        return (noise, noise + COPY * (1 - 2 * noise), noise)
    if action == "split":
        # Two independent events conditional on the tool's fixed signed mean.
        return tuple((1 + t * t) / 2 for t in (Q(3, 4), Q(1, 4), Q(1, 4)))
    raise ValueError(action)


def branches(mass, action, noise):
    yes = tuple(w * p for w, p in zip(mass, likelihood(action, noise), strict=True))
    no = tuple(w - y for w, y in zip(mass, yes, strict=True))
    return no, yes


@dataclass(frozen=True)
class Plan:
    action: str
    value: Q
    children: tuple = ()


def choose(mass, allowed, assumed, remaining=2):
    """Optimize joint success less joint cost. Never normalize a zero mass."""
    i = mass.index(max(mass))
    best = Plan(LAWS[i], mass[i])
    if remaining:
        for action in allowed:
            children = tuple(
                choose(part, allowed, assumed, remaining - 1)
                for part in branches(mass, action, assumed)
            )
            value = sum(child.value for child in children) - COST[action] * sum(mass)
            if value > best.value:
                best = Plan(action, value, children)
    return best


def evaluate(plan, actual, prior=PRIOR):
    """Use a frozen plan even on paths with low assumed likelihood."""
    visits = dict.fromkeys(COST, Q(0))
    correct = dict.fromkeys(LAWS, Q(0))
    depths = [Q(0)] * 3

    def visit(node, mass, depth):
        if node.children:
            visits[node.action] += sum(mass)
            outcomes = branches(mass, node.action, actual)
            for child, part in zip(node.children, outcomes, strict=True):
                visit(child, part, depth + 1)
        else:
            depths[depth] += sum(mass)
            correct[node.action] += mass[LAWS.index(node.action)]

    visit(plan, prior, 0)
    assert sum(depths) == sum(prior) == 1
    assert sum(visits.values()) == depths[1] + 2 * depths[2]
    success = sum(correct.values())
    cost = sum(COST[action] * count for action, count in visits.items())
    return {
        "first": plan.action if plan.children else "stop",
        "success": success,
        "cost": cost,
        "net": success - cost,
        "gain_over_stop": success - cost - max(prior),
        "expected_uses": visits,
        "depth_mass": depths,
        "correct_mass": correct,
    }


def study():
    pairs = {
        law: [ordinary(law, a, b) for a, b in product((-1, 1), repeat=2)]
        for law in LAWS
    }
    assert all(sum(row) == 1 and row == pairs["H"] for row in pairs.values())
    # The ordinary pair leaves the prior unchanged in every branch.
    rows = []
    for assumed, menu in product(ERRORS, MENUS):
        policy = choose(PRIOR, MENUS[menu], assumed)
        for actual in ERRORS:
            metrics = evaluate(policy, actual)
            optimum = choose(PRIOR, MENUS[menu], actual).value
            assert metrics["net"] <= optimum
            if assumed == actual:
                assert policy.value == metrics["net"]
            rows.append(
                {
                    "assumed": assumed,
                    "actual": actual,
                    "menu": menu,
                    "regret_in_menu": optimum - metrics["net"],
                    **metrics,
                }
            )
    return {
        "ordinary_mm_mp_pm_pp": pairs,
        "law_tie_order": LAWS,
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
