"""Exact decision tree for two one-bit interventions."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

from rtm_repair_memodaydory_nightfinch import ACTIONS, HIDDEN, SIG, mean


def trial(m, n, objective):
    @cache
    def law(a):
        return tuple(Q(8 + mean(i, j, m, n, a), 16) for i, j in HIDDEN)

    def update(w, a, y):
        return tuple(
            u * (p if y == 1 else 1 - p) for u, p in zip(w, law(a), strict=True)
        )

    def value(w):
        if objective == "pair":
            return max(w)
        return (
            sum(
                max(
                    sum(p for p, h in zip(w, HIDDEN, strict=True) if h[k] == s)
                    for s in SIG
                )
                for k in (0, 1)
            )
            / 2
        )

    def best(pairs):
        return max(pairs, key=lambda t: t[0])

    @cache
    def second(a, y, b):
        first = update((Q(1, 4),) * 4, a, y)
        return sum(value(update(first, b, x)) for x in SIG)

    def cost(a, b):
        return sum(second(a, y, b) for y in SIG)

    choices = []
    for a in ACTIONS:
        u, v = [best((second(a, y, b), b) for b in ACTIONS) for y in SIG]
        choices.append((u[0] + v[0], (a, u[1], v[1])))
    tree = best(choices)
    fixed = best((cost(a, b), (a, b)) for a, b in product(ACTIONS, repeat=2))
    repeat = best((cost(a, a), a) for a in ACTIONS)
    assert tree[0] >= fixed[0] >= repeat[0] >= cost("ordinary", "ordinary")
    return {
        "adapt": str(tree[0]),
        "tree": tree[1],
        "fixed": str(fixed[0]),
        "actions": fixed[1],
        "repeat": str(repeat[0]),
        "plain": str(cost("ordinary", "ordinary")),
    }


def study():
    return {
        f"{m},{n}": {k: trial(m, n, k) for k in ("pair", "single")}
        for m, n in product((1, 2, 3), repeat=2)
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
