"""ZINC. Optimize answer gain and routing accuracy separately, then replay both."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod

BITS = (0, 1)
CUES = tuple(product(BITS, repeat=3))
STATES = tuple(product(BITS, repeat=3))  # need, world, copying device
GAINS = (Q(-1, 4), Q(0), Q(1, 16), Q(1, 4), Q(3, 4))
HARMS = (Q(1, 8), Q(3, 4))
PRICES = (Q(1, 1024), Q(1, 128), Q(1, 32))
COST = {"R": 1, "F": 3}


def initial(cues):
    """Joint mass of this cue vector and each latent state, before controls."""

    def mass(need, world, copy):
        bit = need ^ world
        likelihood = prod(
            Q(den - 1 if actual == source else 1, den)
            for actual, source, den in zip(
                cues, (bit, bit, 1 - bit), (8, 4, 32), strict=True
            )
        )
        return likelihood / len(STATES)

    return tuple(mass(*s) for s in STATES)


def outcomes(weights, first, action):
    """Split the posterior. A fresh control neither reads nor sets the copy."""
    for y in BITS:
        masses = tuple(
            p
            * (
                int(y == first)
                if copy and first is not None and action == "R"
                else Q(7 if y != world else 1, 8)
            )
            for p, (_, world, copy) in zip(weights, STATES, strict=True)
        )
        stored = y if first is None and action == "R" else first
        yield masses, stored


@cache
def solve(g, h, c, budget=3):
    """Use unnormalized posterior masses so rare outcomes retain their weight."""

    @cache
    def visit(weights, first, left):
        gain = sum(
            p * (g if need else -h)
            for p, (need, _, _) in zip(weights, STATES, strict=True)
        )
        best, tree = max(Q(), gain), int(gain > 0)
        if left and sum(weights):
            for action in ("R", "F"):
                children = [
                    visit(child, stored, left - 1)
                    for child, stored in outcomes(weights, first, action)
                ]
                value = sum(v for v, _ in children) - sum(weights) * c * COST[action]
                if value > best:
                    best, tree = value, (action, tuple(t for _, t in children))
        return best, tree

    plans = [visit(initial(cues), None, budget) for cues in CUES]
    return sum(value for value, _ in plans), tuple(t for _, t in plans)


def replay(trees, g, h, c):
    """Walk observable histories conditional on each true state, without replanning."""
    totals = {k: Q() for k in ("hit", "error", "fix", "lose", "R", "F")}

    def walk(node, n, w, copy, first, p):
        if isinstance(node, int):
            opposite = (Q(1) + (g if n else -h)) / 2
            totals["hit"] += p * (opposite if node else 1 - opposite)
            totals["error"] += p * (n != node)
            if node:
                totals["fix"] += p * opposite
                totals["lose"] += p * (1 - opposite)
            return
        action, children = node
        totals[action] += p
        if copy and first is not None and action == "R":
            walk(children[first], n, w, copy, first, p)
            return
        for y, child in enumerate(children):
            stored = y if action == "R" and first is None else first
            walk(child, n, w, copy, stored, p * Q(1 if y == w else 7, 8))

    for cues, tree in zip(CUES, trees, strict=True):
        for state, p in zip(STATES, initial(cues), strict=True):
            walk(tree, *state, None, p)
    increase = totals["fix"] - totals["lose"]
    if totals["hit"] != Q(1, 2) + (h - g) / 4 + increase:
        raise ArithmeticError("answer mass")
    totals["net"] = increase - c * (totals["R"] + 3 * totals["F"])
    return totals


def trial(g, h, c):
    optimum, value = solve(g, h, c)
    plans = {
        "value": value,
        "route": solve(Q(1), Q(1), c)[1],
        "blind": solve(g, h, c, 0)[1],
        "keep": (0,) * 8,
        "flip": (1,) * 8,
    }
    scores = {tag: replay(tree, g, h, c) for tag, tree in plans.items()}
    if scores["value"]["net"] != optimum or any(
        row["net"] > optimum for row in scores.values()
    ):
        raise ArithmeticError("optimal value mismatch")
    return {"g": g, "h": h, "c": c, **scores}


if __name__ == "__main__":
    print(
        json.dumps(
            [trial(*row) for row in product(GAINS, HARMS, PRICES)],
            sort_keys=True,
            default=str,
            allow_nan=False,
        )
    )
