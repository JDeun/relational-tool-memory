"""DAYMARK. Exact two-check policies for same-event and fresh measurements."""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import prod
from typing import NamedTuple

COST = Fraction(1, 32)
NOISE = (Fraction(3, 4), Fraction(1, 4))
TABLES = ((0, 1, 1), (0, 0, 1))
BITS = (0, 1)


def error_pair(u, v, rho):
    """Joint mass of the tool error U and its same-event reference error V."""
    return NOISE[u] * (rho * (u == v) + (1 - rho) * NOISE[v])


def observe(modes, a, b, g, relations, n1, n2, w, pairs):
    y = (a ^ g ^ n1, b ^ n2)
    s = tuple(r ^ g ^ u for r, (u, _) in zip(relations, pairs, strict=True))
    c = tuple(g ^ v for _, v in pairs)
    index = 2 * a + b
    truth = tuple(
        r if index == 3 else TABLES[m][index]
        for m, r in zip(modes, relations, strict=True)
    )
    return y + s, c + (g ^ w,), truth


def distribution(modes, rho):
    """Group by initial information. Hidden state never enters the planner."""
    groups = defaultdict(Counter)
    recovered = {f"R{m}": Fraction(0) for m in modes}
    prior = Fraction(1, 2 ** (3 + len(modes)))
    for pairs in product(product(BITS, repeat=2), repeat=len(modes)):
        event_mass = prod(error_pair(u, v, rho) for u, v in pairs)
        if not event_mass:
            continue
        for n1, n2, w in product(BITS, repeat=3):
            mass = prior * event_mass * NOISE[n1] * NOISE[n2] * NOISE[w]
            for a, b, g, *relations in product(BITS, repeat=3 + len(modes)):
                initial, signals, truth = observe(
                    modes, a, b, g, relations, n1, n2, w, pairs
                )
                groups[initial][signals, truth] += mass
                for i, m in enumerate(modes):
                    if initial[2 + i] ^ signals[i] == relations[i]:
                        recovered[f"R{m}"] += mass
    expected = 2 ** (2 + len(modes))
    if len(groups) != expected or any(
        rows.total() != Fraction(1, expected) for rows in groups.values()
    ):
        raise ValueError("Incorrect initial observation masses")
    if rho == 1 and any(p != 1 for p in recovered.values()):
        raise ValueError("Same-event error cancellation failed")
    return groups, recovered


class Score(NamedTuple):
    # All contributions include the probability mass reaching this node.
    mass: Fraction
    h: Fraction
    j: Fraction
    checks: Fraction

    def net(self, objective):
        utility = {
            "hit": self.h,
            "H": self.h,
            "J": self.j,
            "balanced": (self.h + self.j) / 2,
        }
        return utility[objective] - COST * self.checks

    def report(self, objective):
        return {
            "H": self.h,
            "J": self.j,
            "checks": self.checks,
            "net": self.net(objective),
        }


def combine(scores, *, check=False):
    mass, h, j, checks = (sum(column) for column in zip(*scores, strict=True))
    return Score(mass, h, j, checks + mass if check else checks)


def terminal(rows, objective):
    targets = Counter()
    for (_, truth), mass in rows.items():
        targets[truth] += mass
    width = 1 if objective == "hit" else 2
    actions = {}
    for action in product(BITS, repeat=width):
        hits = sum(
            p * sum(a == t for a, t in zip(action, truth, strict=True))
            for truth, p in targets.items()
        )
        actions[action] = Score(
            targets.total(), Fraction(hits, width), targets[action], Fraction(0)
        )
    # max retains the first (smallest) action in a complete tie.
    return max(
        actions.items(), key=lambda item: (item[1].net(objective), item[1].h, item[1].j)
    )


def split(rows, index):
    branches = ({}, {})
    for (signals, truth), mass in rows.items():
        branches[signals[index]][signals, truth] = mass
    return branches


def choose(options, objective):
    # Options are inserted in stop, C0, C1, D order, restricted to legal checks.
    return max(
        options, key=lambda key: (options[key].net(objective), -options[key].checks)
    )


def plan(rows, names, objective):
    """Solve one initial information set, allowing one continuation per branch."""
    stop = terminal(rows, objective)[1]
    fixed = {"none": stop}
    immediate = {"stop": stop}
    adaptive = {"stop": stop}
    for i, first in enumerate(names):
        tails = []
        for branch in split(rows, i):
            tail = {"stop": terminal(branch, objective)[1]}
            for j, second in enumerate(names):
                if j != i:
                    tail[second] = combine(
                        (terminal(part, objective)[1] for part in split(branch, j)),
                        check=True,
                    )
            tails.append(tail)
        immediate[first] = fixed[first] = combine(
            (tail["stop"] for tail in tails), check=True
        )
        for second in names[i + 1 :]:
            fixed[f"{first}+{second}"] = combine(
                (tail[second] for tail in tails), check=True
            )
        adaptive[first] = combine(
            (tail[choose(tail, objective)] for tail in tails), check=True
        )
    # At depth one, greedy and adaptive have the same single check remaining.
    # Stopping wins a zero immediate gain because it uses fewer checks.
    first = choose(adaptive, objective)
    policies = {
        "bestFixed": fixed[choose(fixed, objective)],
        "greedy": adaptive[choose(immediate, objective)],
        "adaptive": adaptive[first],
    }
    return fixed, policies, first


def evaluate(groups, names, objective):
    fixed = defaultdict(list)
    policies = defaultdict(list)
    first_mass = dict.fromkeys(("stop", *names), Fraction(0))
    for rows in groups.values():
        sets, choices, first = plan(rows, names, objective)
        for key, score in sets.items():
            fixed[key].append(score)
        for key, score in choices.items():
            policies[key].append(score)
        first_mass[first] += choices["adaptive"].mass
    fixed = {key: combine(scores) for key, scores in fixed.items()}
    policies = {key: combine(scores) for key, scores in policies.items()}
    expected = {"none"} | {
        "+".join(pair) for size in (1, 2) for pair in combinations(names, size)
    }
    if fixed.keys() != expected or sum(first_mass.values()) != 1:
        raise ValueError("Incomplete policy coverage")
    for score in (*fixed.values(), *policies.values()):
        if (
            score.mass != 1
            or not 0 <= score.checks <= 2
            or not 0 <= score.j <= score.h <= 1
        ):
            raise ValueError("Invalid policy score")
    comparisons = {
        "bestUnconditional": fixed[choose(fixed, objective)],
        "bestFixed": policies["bestFixed"],
        "greedy": policies["greedy"],
    }
    gaps = {
        key: policies["adaptive"].net(objective) - score.net(objective)
        for key, score in comparisons.items()
    }
    if min(gaps.values()) < 0:
        raise ValueError("Adaptive value below a feasible policy")
    return {
        "objective": objective,
        "fixed": {key: score.report(objective) for key, score in fixed.items()},
        **{key: score.report(objective) for key, score in policies.items()},
        "adaptiveFirst": first_mass,
        "adaptiveNetGain": gaps,
        "adaptiveStrictlyBetter": {key: gap > 0 for key, gap in gaps.items()},
    }


def run():
    results = []
    for request, modes in (("solo0", (0,)), ("solo1", (1,)), ("joint", (0, 1))):
        names = tuple(f"C{m}" for m in modes) + ("D",)
        objectives = ("hit",) if len(modes) == 1 else ("H", "J", "balanced")
        for rho in (Fraction(0), Fraction(1, 2), Fraction(1)):
            groups, recovered = distribution(modes, rho)
            for objective in objectives:
                results.append(
                    {
                        "request": request,
                        "rho": rho,
                        "recoveryBySXorC": recovered,
                        **evaluate(groups, names, objective),
                    }
                )
    return {"experiment": "DAYMARK", "cost": COST, "budget": 2, "results": results}


if __name__ == "__main__":
    print(json.dumps(run(), default=str, sort_keys=True, indent=2))
