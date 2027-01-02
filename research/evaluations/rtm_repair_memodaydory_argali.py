"""ARGALI. Exact adaptive acquisition with uncertain within-case copy dependence."""

import json
from fractions import Fraction as Q
from functools import cache
from math import prod

STATES = tuple(
    (s * r, b, mode)
    for s in (-1, 1)
    for r, b, mode in [(5, 13, "weak"), (13, 5, "request"), (13, 5, "case")]
)
PRIOR = (2, 1, 1, 2, 1, 1)
H = Q(48, 77)
BASE = 32**2 * 77
FEE = 2048


@cache
def law(state, obs):
    """Unconditional joint likelihood of observations from just one incident."""
    if not obs:
        return Q(1)
    r, b, mode = state
    total = Q(0)
    for e in (-1, 1):
        p = Q(16 + e * r, 32) * Q(16 + e * b * obs[0], 32)
        tail = [Q(16 + e * b * x, 32) for x in obs[1:]]
        if mode == "weak":
            cont = prod(tail)
        elif mode == "case":
            cont = H * int(len(set(obs)) == 1) + (1 - H) * prod(tail)
        elif mode == "request":
            cont = prod(
                H * int(x == obs[0]) + (1 - H) * q
                for x, q in zip(obs[1:], tail, strict=True)
            )
        else:
            raise ValueError("unknown protocol")
        total += p * cont
    return total


@cache
def counts(obs):
    out = []
    for state in STATES:
        p = law(state, obs) * BASE ** len(obs)
        if p.denominator != 1:
            raise ArithmeticError("probability scale")
        out.append(int(p))
    return tuple(out)


def update(w, obs, y):
    old = counts(obs)
    new = counts((*obs, y))
    out = []
    for weight, d, n in zip(w, old, new, strict=True):
        prev, rem = divmod(weight, d)
        if rem or not d:
            raise ArithmeticError("not conditioned on this incident")
        out.append(prev * n)
    return tuple(out)


def terminal(w):
    den = sum(w)
    signal = sum(v * state[0] for state, v in zip(STATES, w, strict=True))
    choices = (24 * den, 16 * den + signal, 16 * den - signal)
    return max(choices) * (FEE // 32), (0, 1, -1)[choices.index(max(choices))]


def plan(cap, fee, budget=8):
    if not 1 <= cap <= 4 or budget < 0 or fee < 0:
        raise ValueError("unsupported budget or cap")

    @cache
    def best(w, obs, left):
        value, tree = terminal(w)
        value *= BASE**left
        if left:
            for arm in "XY" if 0 < len(obs) < cap else "X":
                history = () if arm == "X" else obs
                (v, l), (u, r) = (
                    best(update(w, history, x), history + (x,), left - 1)
                    for x in (-1, 1)
                )
                candidate = v + u - fee * sum(w) * BASE**left
                if candidate > value:
                    value, tree = candidate, (arm, l, r)
        return value, tree

    value, tree = best(PRIOR, (), budget)
    best.cache_clear()
    return {"tree": tree, "net": str(Q(value, FEE * sum(PRIOR) * BASE**budget))}


if __name__ == "__main__":
    plans = {str(c): {str(k): plan(k, c) for k in (1, 2, 3, 4)} for c in (0, 1, 4)}
    print(
        json.dumps(
            {"plans": plans, "states": STATES, "prior": PRIOR},
            sort_keys=True,
            separators=(",", ":"),
        )
    )
