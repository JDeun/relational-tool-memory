"""WHIMBREL. Costed audit plans when the drift regime is unknown."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations
from typing import NamedTuple

HORIZON = 6
FEES = tuple(Q(1, 2**k) for k in range(12, 7, -1))
UNIT = 32768
WORLDS = ("S", "D")
# Net gains above 75% in units of 1/32768, for good and bad freshness.
# Action a resets on a of two signs. Its expected reward increment before
# fees is a(15p-7)/1024. Positive actions pay 2 units plus 13 or 32.
GAINS = ((0, 0), (151, -149), (298, -302))


class Response(NamedTuple):
    gains: tuple
    tree: tuple


def scale(n):
    return 16 * 64**n * n * UNIT


def weighted(values, x):
    return values[1] + x * (values[0] - values[1])


def response(n, fee, x, no_audit=False):
    """Exact best response. x is the prior probability of the static world."""
    cost = fee * UNIT
    if int(cost) != cost:
        raise ValueError("fee not representable on utility grid")
    cost = int(cost)
    left = x.numerator
    right = x.denominator - left

    def key(v):
        return left * v[0] + right * v[1]

    @cache
    def solve(k, sg, sb, dg, db):
        if not k:
            return Response((0, 0), ())

        def option(audit):
            total_s = total_d = 0
            tree = []
            # A branch multiplies both world masses by 16. Prediction then
            # multiplies them by 4. Child and immediate rewards share a scale.
            for u, v in ((13, 3), (3, 13)) if audit else ((16, 16),):
                g, b, h, c = sg * u, sb * v, dg * u, db * v
                scores = [(a * g + d * b, a * h + d * c) for a, d in GAINS]
                action = max(range(3), key=lambda i: key(scores[i]))
                child = solve(k - 1, 4 * g, 4 * b, 3 * h + c, h + 3 * c)
                factor = 4 * 64 ** (k - 1)
                rs, rd = scores[action]
                total_s += (rs - cost * audit * (g + b)) * factor + child.gains[0]
                total_d += (rd - cost * audit * (h + c)) * factor + child.gains[1]
                tree.append((action, child.tree))
            return Response((total_s, total_d), tuple(tree))

        idle = option(False)
        if no_audit:
            return idle
        audit = option(True)
        return audit if key(audit.gains) > key(idle.gains) else idle

    result = solve(n, 15, 1, 15, 1)
    solve.cache_clear()
    return result


def envelope(lines):
    """Minimize the upper envelope over S-priors by endpoints and crossings."""
    points = {Q(0), Q(1)}
    for (s, d), (u, v) in combinations(lines, 2):
        denominator = (s - d) - (u - v)
        if denominator:
            x = Q(v - d, denominator)
            if 0 < x < 1:
                points.add(x)
    return min((max(weighted(line, x) for line in lines), x) for x in points)


def witness(lines, bound, x):
    """Find a pure plan or a mixture of two exposed lines attaining bound."""
    active = [line for line in lines if weighted(line, x) == bound]
    for line in active:
        if min(line) == bound:
            return [(line, Q(1))]
    for a, b in combinations(active, 2):
        m, k = a[0] - a[1], b[0] - b[1]
        if m * k < 0:
            p = Q(-k, m - k)
            return [(a, p), (b, 1 - p)]
    raise ArithmeticError("missing lower-bound plan")


def forward(tree, world, fee):
    """Independent verification by normalized conditional probabilities."""
    flip = Q(1, 4) if world == "D" else Q(0)
    fields = ("audits", "reopen", "net", "hit", "checks", "resets", "trust")
    totals = dict.fromkeys(fields, Q(0))
    counts = [Q(0)] * 3
    frontier = [(Q(1), Q(15, 16), tree, False, False)]
    n = 0
    while frontier:
        n += 1
        children = []
        for mass, prior, node, ignored, reopened in frontier:
            audit = len(node) == 2
            totals["audits"] += mass * audit
            probability = (3 + 10 * prior) / 16
            outcomes = (
                (
                    (probability, prior * 13 / (16 * probability)),
                    (1 - probability, prior * 3 / (16 * (1 - probability))),
                )
                if audit
                else ((Q(1), prior),)
            )
            for (action, child), (prob, q) in zip(node, outcomes, strict=True):
                m = mass * prob
                counts[action] += m
                p = (3 + 10 * q) / 16
                # Reset only on negative first sign or on both signs.
                reset = (Q(0), Q(13, 32), Q(1))[action]
                strong, weak = action * 15 * p / 128, Q(action * 7, 128)
                hit = (7 * strong + 5 * weak + 6 * (1 - strong - weak)) / 8
                totals["hit"] += m * hit
                totals["checks"] += m * (action > 0)
                totals["resets"] += m * reset
                totals["trust"] += m * (strong + weak)
                totals["net"] += m * (hit - fee * audit)
                opening = ignored and action > 0 and not reopened
                totals["reopen"] += m * opening
                if child:
                    next_q = q * (1 - flip) + (1 - q) * flip
                    children.append(
                        (m, next_q, child, ignored or not action, reopened or opening)
                    )
        frontier = children
    if sum(counts) != n or not 0 <= totals["reopen"] <= 1:
        raise ArithmeticError("invalid forward probability")
    totals["net"] -= totals["checks"] / 16384 + totals["resets"] / 1024
    for name in ("hit", "net"):
        totals[name] /= n
    for i in range(3):
        totals[f"action_{i}"] = counts[i]
    return totals


def encode(tree):
    if not tree:
        return ""
    return ("P" if len(tree) == 2 else "N") + "".join(
        str(action) + encode(child) for action, child in tree
    )


def game(n, fee, limit=64):
    unit = scale(n)
    idle = [response(n, fee, Q(i), True) for i in (1, 0)]
    baseline = tuple(plan.gains[i] for i, plan in enumerate(idle))

    @cache
    def best(x):
        return response(n, fee, x)

    def line(plan):
        return tuple(v - b for v, b in zip(plan.gains, baseline, strict=True))

    @cache
    def measure(plan, i):
        stats = forward(plan.tree, WORLDS[i], fee)
        if (stats["net"] - Q(3, 4)) * unit != plan.gains[i]:
            raise ArithmeticError("normalized and unnormalized evaluations disagree")
        return {**stats, "gain": Q(line(plan)[i], unit)}

    def describe(plan):
        return {
            "plan": encode(plan.tree),
            **{name: measure(plan, i) for i, name in enumerate(WORLDS)},
        }

    plans = {line(best(x)): x for x in (Q(0), Q(1))}
    trace = []
    solution = None
    for _ in range(limit):
        floor, x = envelope(plans)
        candidate = line(best(x))
        upper = weighted(candidate, x)
        trace.append({"prior_S": x, "lower": floor / unit, "upper": upper / unit})
        if upper < floor:
            raise ArithmeticError("invalid best response")
        if floor == upper:
            support = witness(plans, floor, x)
            components = [(weight, plans[row]) for row, weight in support]
            mixture = {}
            for i, name in enumerate(WORLDS):
                stats = [(w, measure(best(p), i)) for w, p in components]
                mixture[name] = {
                    k: sum(w * v[k] for w, v in stats) for k in stats[0][1]
                }
            if min(v["gain"] for v in mixture.values()) != upper / unit:
                raise ArithmeticError("mixture fails to attain upper bound")
            solution = {
                "guarantee": upper / unit,
                "both_strict": upper > 0,
                "least_favorable_prior_S": x,
                "mixture": mixture,
                "support": [
                    {"weight": w, "prior_S": p, **describe(best(p))}
                    for w, p in components
                ],
            }
            break
        plans[candidate] = x
    return {
        "solution": solution,
        "trace": trace,
        "no_audit": {name: measure(idle[i], i) for i, name in enumerate(WORLDS)},
        "S_only": describe(best(Q(1))),
        "D_only": describe(best(Q(0))),
        "equal_prior": describe(best(Q(1, 2))),
    }


def main():
    return {
        "epochs": HORIZON,
        "primary_fee": "1/2048",
        "encoding": "Preorder N for no probe, P for probe. Each branch gives an action then its child. P orders fresh before copy.",
        "units": "net, hit and gain are means. reopen is the probability of any positive action after action 0. Other counts are expected totals.",
        "fees": {str(fee): game(HORIZON, fee) for fee in FEES},
    }


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, indent=2, default=str))
