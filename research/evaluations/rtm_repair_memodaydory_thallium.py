"""THALLIUM. Learn a relation sign and an instrument sign from unlabeled pairs."""

import json
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import comb

SIGNS = (-1, 1)
PROBES = "NPC"
WORLDS = tuple(product(SIGNS, repeat=2))
FIXED = tuple(a + b for a, b in combinations_with_replacement(PROBES, 2))
METRICS = ("H", "D", "HD", "joint")


def likelihood(probe, sign, h, d):
    """Probability of one product sign on a fresh pair."""
    mean = {"N": F(h * d, 2), "P": F(h, 2), "C": F(2 * d, 3)}[probe]
    return (1 + sign * mean) / 2


def history(prior, n, positive):
    """Unnormalized masses including all histories with this positive count."""

    def weight(h, d):
        p = likelihood("N", 1, h, d)
        return (
            (prior if h == 1 else 1 - prior)
            / 2
            * comb(n, positive)
            * p**positive
            * (1 - p) ** (n - positive)
        )

    return tuple(weight(h, d) for h, d in WORLDS)


def observe(mass, probe, sign):
    return tuple(
        v * likelihood(probe, sign, h, d)
        for v, (h, d) in zip(mass, WORLDS, strict=True)
    )


def hits(mass):
    """Correct probability mass under each loss. Joint MAP is a separate decision."""
    total = sum(mass)
    out = {"joint": max(mass)}
    for i, name in enumerate(("H", "D", "HD")):
        pos = sum(
            v for v, (h, d) in zip(mass, WORLDS, strict=True) if (h, d, h * d)[i] == 1
        )
        out[name] = max(pos, total - pos)
    return out


def combine(parts):
    total = dict.fromkeys(METRICS, F(0))
    for part in parts:
        for key in METRICS:
            total[key] += part[key]
    return total


def evaluate(mass, policy):
    """The three letters are first, second after minus, second after plus."""
    first, minus, plus = policy
    return combine(
        hits(observe(observe(mass, first, result), follow, final))
        for result, follow in ((-1, minus), (1, plus))
        for final in SIGNS
    )


def best(candidates):
    # Iteration order gives the preregistered N, P, C priority on ties.
    return max(candidates, key=lambda key: candidates[key]["joint"])


def decide(mass):
    policies = {
        "".join(actions): evaluate(mass, actions)
        for actions in product(PROBES, repeat=3)
    }
    fixed = {pair: policies[pair + pair[1]] for pair in FIXED}
    pair = best(fixed)
    policy = best(policies)
    scores = {
        "N4": hits(mass),
        **fixed,
        "after_n4": fixed[pair],
        "adaptive": policies[policy],
    }
    choices = {
        "mass": sum(mass),
        "pair": pair,
        "first": policy[0],
        "minus": policy[1],
        "plus": policy[2],
        "conditional_joint": {
            name: row["joint"] / sum(mass) for name, row in scores.items()
        },
    }
    return scores, choices


def study(prior):
    # Each N-only history leaves P(H=+) unchanged, even after either extra N.
    for n in (4, 5, 6):
        for positive in range(n + 1):
            mass = history(prior, n, positive)
            if sum(mass[2:]) != prior * sum(mass):
                raise ArithmeticError("N-only posterior changed")
    rows = []
    decisions = {}
    for positive in range(5):
        scores, choices = decide(history(prior, 4, positive))
        rows.append(scores)
        decisions[str(positive)] = choices
    if sum(v["mass"] for v in decisions.values()) != 1:
        raise ArithmeticError("N4 mass")
    totals = {name: combine(row[name] for row in rows) for name in rows[0]}
    pair = best({key: totals[key] for key in FIXED})
    gains = {
        "fixed_over_nn": totals[pair]["joint"] - totals["NN"]["joint"],
        "after_n4_over_fixed": totals["after_n4"]["joint"] - totals[pair]["joint"],
        "adaptive_over_after_n4": totals["adaptive"]["joint"]
        - totals["after_n4"]["joint"],
    }
    if min(gains.values()) < 0:
        raise ArithmeticError("nested policy classes")
    return {
        "scores": totals,
        "best_fixed": pair,
        "gains": gains,
        "by_nplus": decisions,
    }


if __name__ == "__main__":
    result = {str(p): study(p) for p in (F(1, 2), F(3, 4))}
    print(json.dumps(result, default=str, sort_keys=True))
