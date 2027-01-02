"""R9668. Exact query planning under uncertainty about replica independence."""

from fractions import Fraction as F
from functools import cache
from math import prod

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaytwincache_exact as old
from rtm_prefix_locks import PINS
from rtm_repair_memodaycausedp_data import START, reachable

REG = "29725605d4af104ff629e6abd27f4e6bb53f2eea"
NAMES = ("data", "measure", "policy", "score", "verify")
PLANS = ("independent", "source", "brier")


def file(n, label):
    if n not in range(9668, 9673) or label != NAMES[n - 9668]:
        raise ValueError("Unknown allocation stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycopyplan-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9668]), PINS[n])


def meta(n, sources, layout, **extra):
    return dict(
        run=n,
        registration=REG,
        sources=[PINS[k] for k in sources],
        layout=layout,
        **extra,
    )


@cache
def local(rho, r):
    return tuple(
        tuple((1 - rho) * x + rho * y for x, y in zip(a, b, strict=True))
        for a, b in zip(old._site(r, False), old._site(r, True), strict=True)
    )


@cache
def masses(state, rho=None):
    rows = []
    for rate in (F(0), F(1, 2), F(1)) if rho is None else (rho,):
        for r in old._REGIMES:
            table = local(rate, r)
            weight = prod(
                sum(row) ** n for row, n in zip(table[1:], state, strict=True)
            )
            if weight:
                rows.append((weight, table))
    return tuple(rows)


@cache
def mass(state, rho=None):
    return sum(w for w, _ in masses(state, rho))


@cache
def posterior(state, rho=None):
    cells = masses(state, rho)
    if not cells:
        raise ValueError("Impossible observations")
    total = mass(state, rho)
    return tuple(
        sum((w * t[j][1] / sum(t[j]) for w, t in cells if sum(t[j])), F(0)) / total
        for j in range(6)
    )


def metrics(state, rho=None):
    # Prediction always marginalizes rho, including when evaluating a fixed world.
    trust = posterior(state)
    oracle = posterior(state, rho)
    counts = (32 - sum(state), *state)
    hits = loss = F(0)
    for n, p, q in zip(counts, trust, oracle, strict=True):
        hits += n * (q if p > F(1, 2) else 1 - q if p < F(1, 2) else F(1, 2))
        loss += n * (q * (1 - p) ** 2 + (1 - q) * p**2)
    return hits, loss


def branches(state, action, rho=None):
    if action not in range(3) or action and not state[action - 1]:
        raise ValueError("Unavailable action")
    total = mass(state, rho)
    for mismatch in (0, 1):
        next_counts = list(state)
        if action:
            next_counts[action - 1] -= 1
            next_counts[1 + action + mismatch] += 1
        else:
            next_counts[mismatch] += 1
        child = tuple(next_counts)
        prob = mass(child, rho) / total
        if prob:
            yield prob, child


@cache
def optimum(state, loss):
    if old._spent(state) == 8:
        h, b = metrics(state)
        return (-b if loss else h), -1
    options = []
    for a in range(3):
        if a and not state[a - 1]:
            continue
        reward = sum(p * optimum(child, loss)[0] for p, child in branches(state, a))
        options.append((reward, a))
    return max(options, key=lambda item: item[0])


def action(state, j):
    if old._spent(state) == 8:
        return -1
    return old.best(state)[1] if j == 0 else optimum(state, j == 2)[1]


@cache
def expected(state, j, rho):
    if old._spent(state) == 8:
        return metrics(state, rho)
    rows = [
        (p, expected(child, j, rho))
        for p, child in branches(state, action(state, j), rho)
    ]
    return tuple(sum(p * pair[k] for p, pair in rows) for k in (0, 1))


def report():
    states = reachable()
    actions = np.array([[action(s, j) for s in states] for j in range(3)], np.int8)
    baseline = np.array(
        [
            list(map(float, posterior(s))) if old._spent(s) == 8 else [0.0] * 6
            for s in states
        ]
    )
    values = [
        [[float(v) for v in expected(START, j, r)] for r in (F(0), F(1, 2), F(1))]
        for j in range(3)
    ]
    for j in (1, 2):
        target = optimum(START, j == 2)[0]
        assert expected(START, j, None)[j - 1] == (target if j == 1 else -target)
    return meta(
        9668,
        [9639, 9650],
        "All feasible states and three fixed action tables. Final readers share the same joint posterior. Expected correct sources and summed Brier loss per 32 sites by policy and true copy probability.",
        policies=PLANS,
    ), {
        "states": np.array(states, np.int8),
        "actions": actions,
        "posterior": baseline,
        "expected": np.array(values),
    }


if __name__ == "__main__":
    io.save(file(9668, "data"), *report())
