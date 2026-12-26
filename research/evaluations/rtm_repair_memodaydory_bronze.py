"""BRONZE. Plan with a latent copying source and evaluate frozen actions separately."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod

STATES = tuple(product((0, 1), ("I", "C")))
CUES = tuple(product((0, 1), repeat=3))
PRICES = (Q(1, 256), Q(1, 64), Q(1, 32), Q(1, 8))
OPTIONS = {
    "stop": (),
    "regular": ("R",),
    "fresh": ("F",),
    "joint": ("R", "F"),
    "independent": ("R", "F"),
}
COST = {"R": 1, "F": 3}


def likelihood(w, n, cues):
    truth = (n ^ w, n ^ w, n ^ w ^ 1)
    return prod(
        Q(1 if a != b else d - 1, d)
        for a, b, d in zip(truth, cues, (8, 4, 32), strict=True)
    )


TABLE = {
    (w, n, c): likelihood(w, n, c) / 2 for w, n, c in product((0, 1), (0, 1), CUES)
}


def response(w, device, first, action, y):
    if device == "C" and first is not None and action == "R":
        return Q(first == y)
    return Q(7 if y != w else 1, 8)


def update(first, action, y):
    return y if first is None and action == "R" else first


def branch(mass, first, action, y):
    return tuple(
        x * response(*state, first, action, y)
        for x, state in zip(mass, STATES, strict=True)
    )


def terminal(mass):
    prior = (sum(mass[:2]), sum(mass[2:]))
    errors = Q()
    choices = ""
    for cue in CUES:
        post = [sum(prior[w] * TABLE[w, n, cue] for w in (0, 1)) for n in (0, 1)]
        errors += min(post)
        choices += str(int(post[1] > post[0]))
    return errors, choices


def solve(c, key, limit=3):
    @cache
    def visit(mass, first, left):
        total = sum(mass)
        value, route = terminal(mass)
        tree = {"pick": route}
        if left and total:
            for action in OPTIONS[key]:
                sub = [
                    visit(
                        branch(mass, first, action, y),
                        update(first, action, y),
                        left - 1,
                    )
                    for y in (0, 1)
                ]
                loss = total * c * COST[action] + sum(z for z, _ in sub)
                if loss < value:
                    value = loss
                    tree = {"ask": action, "after": [t for _, t in sub]}
        return value, tree

    init = (Q(1, 2), Q(), Q(1, 2), Q()) if key == "independent" else (Q(1, 4),) * 4
    return visit(init, None, limit)


def score(tree, device, c):
    stats = {"error": Q(), "R": Q(), "F": Q(), "choice": Q()}

    def replay(node, w, first, mass):
        if "pick" in node:
            for n in (0, 1):
                for cue, z in zip(CUES, node["pick"], strict=True):
                    p = mass * TABLE[w, n, cue]
                    stats["error"] += p * (int(z) != n)
                    stats["choice"] += p * int(z)
        else:
            action = node["ask"]
            stats[action] += mass
            for y, sub in enumerate(node["after"]):
                p = mass * response(w, device, first, action, y)
                if p:
                    replay(sub, w, update(first, action, y), p)

    for w in (0, 1):
        replay(tree, w, None, Q(1, 2))
    stats["loss"] = stats["error"] + c * (stats["R"] + 3 * stats["F"])
    return stats


def audit(c, key):
    value, tree = solve(c, key)
    data = {d: score(tree, d, c) for d in ("I", "C")}
    data["mix"] = {k: (v + data["C"][k]) / 2 for k, v in data["I"].items()}
    if value != data["I" if key == "independent" else "mix"]["loss"]:
        raise ArithmeticError("replay")
    return {"plan": tree, "expected": value, **data}


if __name__ == "__main__":
    print(
        json.dumps(
            {str(c): {key: audit(c, key) for key in OPTIONS} for c in PRICES},
            sort_keys=True,
            default=str,
            allow_nan=False,
        )
    )
