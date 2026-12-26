"""SQUALL. Exact cost of hiding dependence between tool and diagnostic errors."""

import json
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, product
from typing import NamedTuple

# Weight order is (low p,low e), (low,high), (high,low), (high,high).
# Z uses a fresh tool on every draw. Neither Z nor E is a target observation.
RATES = {"Z": (5, 7, 11, 9), "E": (2, 6, 2, 6)}
SCALE = 128
COSTS = (1, 2, 4, 8)
DEPTH = 2


class Score(NamedTuple):
    hits: int
    checks: int

    def net(self, cost):
        return self.hits - cost * self.checks


class Decision(NamedTuple):
    score: Score
    action: str
    answer: int
    children: tuple
    values: dict

    def best(self):
        top = max(self.values.values())
        return tuple(key for key, v in self.values.items() if v == top)


def priors():
    for a in range(17):
        for b in range(17 - a):
            for c in range(17 - a - b):
                yield a, b, c, 16 - a - b - c


def moments(w):
    # Cov(p,e)=Cov(highP,highE)/8. Compute once from E[pe]-E[p]E[e].
    a, b, c, d = w
    if min(w) < 0 or sum(w) != 16:
        raise ValueError("Invalid prior")
    cov = (
        4 * (a + 3 * b + 3 * c + 9 * d)
        - (a + b + 3 * c + 3 * d) * (a + 3 * b + c + 3 * d) // 4
    )
    return c + d, b + d, cov


def restore(u, v, cov):
    d, rem = divmod(cov + u * v, 16)
    w = 16 - u - v + d, v - d, u - d, d
    if rem or min(w) < 0:
        raise ValueError("Incompatible moments")
    return w


def branches(w, action):
    rates = RATES[action]
    return tuple(
        tuple(x * (r if bit else 16 - r) for x, r in zip(w, rates, strict=True))
        for bit in (0, 1)
    )


def leaf(w, depth, answer=None):
    unit = 16**depth
    one = 32 * (sum(w) + 2 * sum(w[2:]))
    zeros = SCALE * sum(w) - one
    if answer is None:
        answer = int(one > zeros)
    return Score(unit * (one if answer else zeros), 0), answer


def join(left, right, mass):
    return Score(left.hits + right.hits, mass + left.checks + right.checks)


def optimize(w, cost, depth=DEPTH):
    """Integer scores with denominator 128 sum(w) 16**depth."""
    top, answer = leaf(w, depth)
    values = {"stop": top.net(cost)}
    action = "stop"
    children = ()
    if depth:
        for key in ("Z", "E"):
            pair = tuple(optimize(child, cost, depth - 1) for child in branches(w, key))
            score = join(pair[0].score, pair[1].score, sum(w) * 16**depth)
            values[key] = score.net(cost)
            if values[key] > values[action]:
                top, action, children = score, key, pair
    return Decision(top, action, answer, children, values)


def enumerate_plans(cost, depth=DEPTH):
    """Check every strategy using four state-specific payoffs, without Bayes updates."""
    unit = 16**depth
    for predicted in (0, 1):
        yield (
            "stop",
            tuple(32 * unit * (p if predicted else 4 - p) for p in (1, 1, 3, 3)),
        )
    if depth:
        sub = [v for _, v in enumerate_plans(cost, depth - 1)]
        for action, rates in RATES.items():
            for zero, one in product(sub, repeat=2):
                yield (
                    action,
                    tuple(
                        (16 - q) * a + q * b - cost * unit
                        for a, b, q in zip(zero, one, rates, strict=True)
                    ),
                )


def verify(plans, w, decision):
    by_action = {}
    a, b, c, d = w
    for action, (x, y, z, t) in plans:
        net = a * x + b * y + c * z + d * t
        if action not in by_action or by_action[action] < net:
            by_action[action] = net
    if decision.values != by_action:
        raise ArithmeticError("Enumeration mismatch")


def force(w, cost, plan, fixed, depth=DEPTH):
    """Follow the first fixed stages, then re-optimize with the full prior.

    Depth counts possible probes only. Stage three locks the final readout,
    including on paths stopped early. Otherwise any stopped answer is free.
    """
    if fixed == 0:
        return optimize(w, cost, depth).score
    if plan.action == "stop":
        return leaf(w, depth, plan.answer if fixed > depth else None)[0]
    left, right = (
        force(child, cost, sub, fixed - 1, depth - 1)
        for child, sub in zip(branches(w, plan.action), plan.children, strict=True)
    )
    return join(left, right, sum(w) * 16**depth)


def describe(w, plan):
    denominator = SCALE * sum(w) * 16**DEPTH
    return {
        "weights": w,
        "covariance": Q(moments(w)[2], 2048),
        "best": plan.best(),
        "netByFirst": {k: Q(v, denominator) for k, v in plan.values.items()},
    }


def compare(groups, cost):
    total = sum(map(len, groups.values()))
    unit = total * 16 * 16**DEPTH
    denom = SCALE * unit
    scores = [0] * 4
    checks = [0, 0]
    first = [Counter(), Counter()]
    counts = Counter(
        {
            key: 0
            for key in (
                "strictPairs",
                "conflictGroups",
                "noCommonFirstGroups",
                "noCommonPlanGroups",
                "noCommonPlanPriors",
                "positiveRegret",
                "firstLoss",
                "secondLoss",
                "readoutLoss",
                "firstChanged",
                "firstTied",
            )
        }
    )
    plans = list(enumerate_plans(cost))
    witness = None
    for pri in groups.values():
        mix = tuple(map(sum, zip(*pri, strict=True)))
        pooled = optimize(mix, cost)
        verify(plans, mix, pooled)
        rows = [(w, optimize(w, cost)) for w in pri]
        common = set.intersection(*(set(plan.best()) for _, plan in rows))
        counts["noCommonFirstGroups"] += not common
        conflict = False
        for (a, x), (b, y) in combinations(rows, 2):
            if set(x.best()).isdisjoint(y.best()):
                counts["strictPairs"] += 1
                conflict = True
                if witness is None:
                    witness = [describe(a, x), describe(b, y)]
        counts["conflictGroups"] += conflict
        value = loss = 0
        for w, plan in rows:
            verify(plans, w, plan)
            a = plan.score
            b, c, d = (force(w, cost, pooled, t) for t in (1, 2, 3))
            net = [s.net(cost) for s in (a, b, c, d)]
            if not net[0] >= net[1] >= net[2] >= net[3]:
                raise ArithmeticError("Negative regret")
            value += net[-1]
            loss += net[0] - net[-1]
            checks[0] += a.checks
            checks[1] += d.checks
            scores = [x + y for x, y in zip(scores, net, strict=True)]
            counts["firstChanged"] += plan.action != pooled.action
            counts["firstTied"] += len(plan.best()) > 1
            counts["positiveRegret"] += net[0] > net[3]
            for i, key in enumerate(("firstLoss", "secondLoss", "readoutLoss")):
                counts[key] += net[i] > net[i + 1]
            first[0][plan.action] += 1
            first[1][pooled.action] += 1
        if value != pooled.score.net(cost):
            raise ArithmeticError("Pooled policy not linear in the prior")
        counts["noCommonPlanGroups"] += loss > 0
        counts["noCommonPlanPriors"] += len(pri) * (loss > 0)
    v = [Q(x, denom) for x in scores]
    probes = [Q(x, unit) for x in checks]
    return {
        "plans": len(plans),
        "cost": Q(cost, SCALE),
        "fullHit": v[0] + Q(cost, SCALE) * probes[0],
        "pooledHit": v[3] + Q(cost, SCALE) * probes[1],
        "full": v[0],
        "pooled": v[3],
        "regret": v[0] - v[3],
        "firstLoss": v[0] - v[1],
        "secondLoss": v[1] - v[2],
        "readoutLoss": v[2] - v[3],
        "fullChecks": probes[0],
        "pooledChecks": probes[1],
        "fullFirst": first[0],
        "pooledFirst": first[1],
        "counts": counts,
        "disjointWitness": witness,
    }


def run():
    groups = defaultdict(list)
    for w in priors():
        u, v, cov = moments(w)
        if restore(u, v, cov) != w:
            raise ArithmeticError("Joint prior restoration")
        groups[u, v].append(w)
    if len(groups) != 289 or sum(map(len, groups.values())) != 969:
        raise ArithmeticError("Incomplete grid")
    return {
        "experiment": "SQUALL",
        "priors": 969,
        "groups": len(groups),
        "restored": 969,
        "rows": [compare(groups, cost) for cost in COSTS],
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, default=str, separators=(",", ":")))
