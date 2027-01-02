"""R9093. Exact finite-horizon Bayes inspection policy under a fixed 1/4 prior."""

from fractions import Fraction
from functools import cache
from math import prod

import numpy as np
import rtm_repair_memodaydoublecheck_data as data

P = Fraction(1, 4)
DONE = 9


def rank(v):
    return abs(v), -v


def belief(state):
    # Likelihood ratio independent/shared when every probed group agrees.
    ratio = prod((P if v > 0 else 1 - P) ** (abs(v) - 1) for v in state if v)
    return 1 / (1 + Fraction(ratio))


def probability(v, w):
    return P if v == 0 else w * int(v > 0) + (1 - w) * P


def successors(state, v, change):
    if v and (v > 0) != change:
        return None
    new = list(state)
    new.remove(v)
    new.append(v + (1 if change else -1))
    return tuple(sorted(new))


def solve():
    table = {}

    @cache
    def visit(state):
        used = sum(map(abs, state))
        w = belief(state)
        if used == 8:
            loss = Fraction(0)
            for v in state:
                q = probability(v, w)
                loss += (8 - abs(v)) * min(q, 1 - q)
            table[state] = (loss, DONE, w)
            return loss
        options = []
        for v in sorted(set(state), key=rank):
            q = probability(v, w)
            costs = []
            for outcome in (False, True):
                new = successors(state, v, outcome)
                # A contradiction identifies independent switches. All remaining
                # slots have the same error cost after filling the budget.
                costs.append((64 - 8) * P if new is None else visit(new))
            options.append(((1 - q) * costs[0] + q * costs[1], v))
        loss, action = min(options, key=lambda row: row[0])
        table[state] = (loss, action, w)
        return loss

    visit((0,) * 8)
    keys = sorted(table)
    return {
        "states": np.array(keys),
        "action": np.array([table[s][1] for s in keys]),
        "loss": np.array([float(table[s][0]) for s in keys]),
        "posterior": np.array([float(table[s][2]) for s in keys]),
    }


def report():
    return {
        "run": 9093,
        "registration": data.REG,
        "sources": [data.PINS[9092]],
        "layout": "Each state holds eight sorted signed counts with homogeneous observations; positive means changed. Action chooses group by signed count. 9 marks terminal. Exact fractions until serialization.",
    }, solve()


if __name__ == "__main__":
    data.io.save(data.file(9093, "fit"), *report())
