"""R9639. Allocate eight probes for global cause identification versus local decisions."""

from fractions import Fraction
from functools import cache

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaytwincache_exact as model
from rtm_prefix_locks import PINS

REG = "37ac635ac5776ed3f599baabcec5af853599cc2e"
NAMES = ("data", "measure", "policy", "score", "verify")
START = (0,) * 5


def file(n, label):
    if n not in range(9639, 9644) or label != NAMES[n - 9639]:
        raise ValueError("Invalid explanation probe stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycausedp-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9639]), PINS[n])


def terminal(state, shared):
    a, b = model._likelihood(state, False)
    u, v = model._likelihood(state, shared)
    return Fraction(1, 2) if a == b else (u if a > b else v) / (u + v)


@cache
def best(state):
    if model._spent(state) == 8:
        return terminal(state, False), -1
    top = Fraction(-1), -1
    for action in range(3):
        if action and not state[action - 1]:
            continue
        expectation = sum(
            p * best(branch)[0] for p, branch in model._branches(state, action, False)
        )
        if expectation > top[0]:
            top = expectation, action
    return top


@cache
def evaluate(state, new, shared):
    if model._spent(state) == 8:
        return terminal(state, shared)
    action = (best if new else model.best)(state)[1]
    return sum(
        p * evaluate(branch, new, shared)
        for p, branch in model._branches(state, action, shared)
    )


def reachable():
    states = {START}
    for depth in range(8):
        frontier = [state for state in states if model._spent(state) == depth]
        for state in frontier:
            for action in range(3):
                if not action or state[action - 1]:
                    states.update(
                        branch for _, branch in model._branches(state, action, False)
                    )
    return sorted(states)


def report():
    rows = reachable()
    actions = np.asarray([best(s)[1] for s in rows], np.int8)
    old = np.asarray([model.best(s)[1] for s in rows], np.int8)
    expected = [
        [evaluate(START, mode, shared) for shared in (False, True)]
        for mode in (False, True)
    ]
    assert expected[1][0] == best(START)[0] and expected[1][0] >= expected[0][0]
    return {
        "run": 9639,
        "registration": REG,
        "sources": [PINS[9453]],
        "exact": [[str(v) for v in row] for row in expected],
        "layout": "All feasible evidence states. Standard maximizes correct site directions; actions maximizes global explanation accuracy. Rows standard/new, columns independent/shared. Decisions inferred assuming independent errors, ties half.",
    }, {
        "states": np.asarray(rows, np.int8),
        "actions": actions,
        "standard": old,
        "accuracy": np.asarray(expected, float),
    }


if __name__ == "__main__":
    io.save(file(9639, "data"), *report())
