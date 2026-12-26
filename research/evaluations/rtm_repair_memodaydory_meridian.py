"""MERIDIAN. Price sequential calibration under observationally identical causes."""

import json
from fractions import Fraction as Q
from math import comb
from typing import NamedTuple

import rtm_repair_memodaydory_polestar as p
from rtm_repair_memodaydory_polestar import t

LIMIT = 16
USES = (1, 4, 8, 16, 32, 64, 128, 256, 1024)
# Likelihood numerators for a match, conditional on equal reports, denominator 50.
MATCH = (49, 37)


class Outcome(NamedTuple):
    net: Q
    diagnosis: Q
    count: Q


def posterior(n, m):
    a, b = [r**m * (50 - r) ** (n - m) for r in MATCH]
    return a, b, Q(a + b, 2 * 50**n)


def node(n, m, rows, mass):
    left, right, _ = posterior(n, m)
    total = 0
    for base, u, v, x, y in rows:
        # Extra utility of querying Z, conditional on each audit response.
        first = max(
            0, 64 * abs(left * u[1] + right * x[1]) - left * u[0] - right * x[0]
        )
        second = max(
            0, 64 * abs(left * v[1] + right * y[1]) - left * v[0] - right * y[0]
        )
        weight = base[0] * (left + right)
        skip = (left + right) * max(0, 64 * abs(base[1]) - base[0])
        total += 63 * weight + max(skip, first + second - weight)
    return Outcome(
        Q(total, 128 * mass * (left + right)), Q(max(left, right), left + right), Q(0)
    )


def mix(values):
    return Outcome(*(sum(prob * v[i] for prob, v in values) for i in range(3)))


def step(a, b, prob):
    z = mix([(prob, a), (1 - prob, b)])
    return Outcome(z.net, z.diagnosis, z.count + 1)


def price(v, uses, diagnose=False):
    return (v.diagnosis if diagnose else v.net) - v.count * t.COST / uses


def solve(nodes, limit, uses, diagnose):
    fixed = []
    states = {}
    for n in range(limit, -1, -1):
        fixed.append(
            mix(
                [
                    (comb(n, m) * posterior(n, m)[2], nodes[n, m]._replace(count=Q(n)))
                    for m in range(n + 1)
                ]
            )
        )
        for m in range(n + 1):
            stop = nodes[n, m]
            if n < limit:
                chance = posterior(n + 1, m + 1)[2] / posterior(n, m)[2]
                more = step(states[n + 1, m + 1], states[n + 1, m], chance)
                if price(more, uses, diagnose) > price(stop, uses, diagnose):
                    stop = more
            states[n, m] = stop
    best = max(reversed(fixed), key=lambda v: price(v, uses, diagnose))
    adaptive = states[0, 0]
    if price(adaptive, uses, diagnose) < price(best, uses, diagnose):
        raise ArithmeticError("stopping recursion")
    return best, adaptive


def record(x, uses):
    return {
        "expected_audits": x.count,
        "F": x.net,
        "diagnosis": x.diagnosis,
        "net": price(x, uses),
    }


def study():
    bins, joint, _, scale = t.inputs()
    full = t.data(bins, joint)
    rows = []
    for pair in full:
        for key in p.LIKELIHOOD:
            up, down = p.branches(pair, key)
            rows.append((t.pool(up), *up, *down))
    mass = len(bins) * scale ** (t.N + 2) * p.SCALE
    if sum(r[0][0] for r in rows) != mass:
        raise ArithmeticError("probability")
    nodes = {
        (n, m): node(n, m, rows, mass) for n in range(LIMIT + 1) for m in range(n + 1)
    }
    result = []
    for uses in USES:
        fixed, adapt = solve(nodes, LIMIT, uses, False)
        _, diagnose = solve(nodes, LIMIT, uses, True)
        if price(adapt, uses) < price(diagnose, uses):
            raise ArithmeticError("goal mismatch")
        result.append(
            {
                "uses": uses,
                "skip": record(nodes[0, 0], uses),
                "fixed": record(fixed, uses),
                "adaptive": record(adapt, uses),
                "classify": record(diagnose, uses),
            }
        )
    return {
        "study": "MERIDIAN",
        "limit": LIMIT,
        "cost": t.COST,
        "rows": result,
        "objective": "N independent forecasts or N classifications of one shared cause. F includes per-item costs, net also deducts the calibration fee per forecast.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
