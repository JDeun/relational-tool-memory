"""RIBBONRAY. Decisions with persistent device faults and a drifting tool law.

A state is an integer ray for the distribution on (U,V0,V1) before or
after a measurement. U changes after a prediction. V persists. The target
and the measured calibration tool are independent conditional on U.
No scores or target labels enter the filter. All values are per four
predictions, in units of one correct prediction.
"""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import gcd
from typing import NamedTuple

STATES = tuple(product((1, -1), repeat=3))
KINDS = ("single", "common")
END = 4


class Model(NamedTuple):
    kind: str
    initial: Q
    rho: Q
    bias: Q
    cost: Q


def ray(values):
    x = tuple(values)
    g = gcd(*x)
    if not g or min(x) < 0 or len(x) != 8:
        raise ValueError("invalid belief")
    return tuple(a // g for a in x)


def start(model):
    a, b = model.initial.as_integer_ratio()
    v = {"single": (2, 1, 1, 0), "common": (3, 0, 0, 1)}[model.kind]
    return ray(k * j for k in (a, b - a) for j in v)


def step(model, state):
    p, q = ((1 + model.rho) / 2).as_integer_ratio()
    return ray(p * x + (q - p) * state[i ^ 4] for i, x in enumerate(state))


@cache
def likelihood(bias, index, reply):
    # A pair of independent 1/8 flips contributes the product bias 9/16.
    a, b = (bias * Q(9, 16)).as_integer_ratio()
    for_v = []
    for h in STATES:
        v = h[1 + index]
        num = b + a * h[0] * v * reply[0] if reply else 1
        if len(reply) == 2:
            num *= 16 + 9 * v * reply[1]
        for_v.append(num)
    return tuple(for_v), (2 * b if reply else 1) * (32 if len(reply) == 2 else 1)


def outcomes(model, t, state, action):
    if not 0 <= t < END or action not in (0, 1, 2):
        raise ValueError("time or action")
    for reply in product((1, -1), repeat=action):
        ll, den = likelihood(model.bias, t % 2, reply)
        new = tuple(x * l for x, l in zip(state, ll, strict=True))
        yield reply, Q(sum(new), sum(state) * den), ray(new)


def margin(state):
    return Q(sum(state[:4]) - sum(state[4:]), sum(state))


def answer(state):
    return 1 if margin(state) >= 0 else -1


def credit(model, state, sign):
    return (1 + sign * model.bias * margin(state)) / 2


@cache
def choose(model, t, state, mode="optimal"):
    best = None
    for act in range({"never": 1, "no_y": 2}.get(mode, 3)):
        value = -model.cost * act
        for _, p, post in outcomes(model, t, state, act):
            future = 0
            if mode != "myopic" and t + 1 < END:
                future = choose(model, t + 1, step(model, post), mode)[1]
            value += p * (credit(model, post, answer(post)) + future)
        if best is None or value > best[1]:
            best = (act, value)
    return best


def evaluate(truth, mode):
    agent = truth
    if mode == "wrong_pair":
        agent = truth._replace(kind=KINDS[1 - KINDS.index(truth.kind)])
    if mode == "stale":
        agent = truth._replace(rho=Q(1))
    planner = mode if mode in ("myopic", "no_y", "never") else "optimal"
    count = [[Q(0)] * 3 for _ in range(END)]
    hit = [Q(0)] * END

    def visit(t, state, belief, mass):
        act = choose(agent, t, belief, planner)[0]
        count[t][act] += mass
        paths = zip(
            outcomes(truth, t, state, act), outcomes(agent, t, belief, act), strict=True
        )
        for (obs, p, post), (obs2, _, inferred) in paths:
            assert obs == obs2
            hit[t] += mass * p * credit(truth, post, answer(inferred))
            if t + 1 < END:
                visit(t + 1, step(truth, post), step(agent, inferred), mass * p)

    visit(0, start(truth), start(agent), Q(1))
    assert all(sum(row) == 1 for row in count)
    reports = sum(x + 2 * y for _, x, y in count)
    result = {
        "hits": sum(hit),
        "net": sum(hit) - truth.cost * reports,
        "fee": truth.cost * reports,
        "reports": reports,
        "steps": hit,
        "actions": count,
    }
    if mode in ("optimal", "never", "no_y"):
        assert result["net"] == choose(truth, 0, start(truth), planner)[1]
    return result


def case(truth):
    rows = {
        mode: evaluate(truth, mode)
        for mode in ("optimal", "myopic", "no_y", "never", "wrong_pair", "stale")
    }
    for row in rows.values():
        row["loss"] = rows["optimal"]["net"] - row["net"]
        assert row["loss"] >= 0
    return {"model": truth._asdict(), "policies": rows}


def main():
    cases = [
        case(Model(k, Q(7, 8), r, Q(3, 4), c))
        for k, r, c in product(KINDS, (Q(1), Q(1, 2), Q(0)), (Q(1, 64), Q(1, 16)))
    ]
    print(
        json.dumps(
            {"horizon": END, "cases": cases}, default=str, sort_keys=True, indent=2
        )
    )


if __name__ == "__main__":
    main()
