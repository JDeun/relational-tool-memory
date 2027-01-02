"""DRONGO. Use the rank of an exchangeable report sequence as a discrete coin."""

import json
from fractions import Fraction as Q
from itertools import product
from math import ceil, comb, floor, prod

import rtm_repair_memodaydory_curlew as c

DEVICES = (
    (Q(1, 6), Q(2, 3), Q(3, 4)),
    (Q(7, 10), Q(4, 5), Q(2, 3)),
    (Q(3, 8), Q(5, 8), Q(7, 8)),
)
SIZES = tuple(comb(5, k) for k in range(6))


def fixed(rule):
    return tuple((action,) * m for action, m in zip(rule, SIZES, strict=True))


def candidates(single, support):
    if not 1 <= len(support) <= 2 or sum(w for w, _ in support) != 1:
        raise ValueError("expected one or two component rules")
    result = {fixed(single)}
    result.update(fixed(rule) for _, rule in support)
    if len(support) == 2:
        (w, a), (_, b) = support
        per_count = []
        for x, y, m in zip(a, b, SIZES, strict=True):
            # First j ranks choose x. Equal actions give one distinct rule.
            amounts = {floor(w * m), ceil(w * m)}
            per_count.append({(x,) * j + (y,) * (m - j) for j in amounts})
        result.update(product(*per_count))
    return sorted(result)


def grouped(table, rule):
    hit = requests = Q(0)
    for row, actions, m in zip(table, rule, SIZES, strict=True):
        if len(actions) != m:
            raise ValueError("incorrect number of ranks")
        for action in actions:
            hit += row[action][0] / m
            requests += row[action][1] / m
    return hit, requests


def ordered(pi, u, v, rule):
    # No binomial coefficient here. Reconstruct the law of each of the 32
    # ordered sequences directly for each possible hidden channel.
    ranks = [0] * len(SIZES)
    hit = requests = total = Q(0)
    for sequence in product("AB", repeat=5):
        k = sequence.count("A")
        action = c.ACTIONS[rule[k][ranks[k]]]
        ranks[k] += 1
        for channel, prior, p in (("A", pi, u), ("B", 1 - pi, 1 - v)):
            mass = prior * prod(p if s == "A" else 1 - p for s in sequence)
            total += mass
            for x, y in product((-1, 1), repeat=2):
                signals = {"A": x, "B": y}
                truth = signals[channel]
                if x == y or len(action) == 1:
                    hit += mass * (signals[action[0]] == truth) / 4
                else:
                    requests += mass / 4
                    for choice, chance in zip(action, (p, 1 - p), strict=True):
                        hit += mass * chance * (signals[choice] == truth) / 4
    if total != 1 or tuple(ranks) != SIZES:
        raise ArithmeticError("incomplete sequence enumeration")
    return hit, requests


def assess(device, tables, ceiling, rule):
    pi, u, v = device
    result = {}
    for name, prevalence, table, upper in zip(
        ("same", "shift"), (pi, 1 - pi), tables, ceiling, strict=True
    ):
        hit, requests = ordered(prevalence, u, v, rule)
        if (hit, requests) != grouped(table, rule):
            raise ArithmeticError("conditional rank calculation disagrees")
        net = hit - requests * c.FEE
        if net > upper:
            raise ArithmeticError("exceeds informed optimum")
        result[name] = {
            "hit": hit,
            "requests": requests,
            "net": net,
            "regret": upper - net,
        }
    result["worst"] = max(result["same"]["regret"], result["shift"]["regret"])
    return result


def solve(device):
    pi, u, v = device
    tables = [[c.row(p, u, v, k) for k in range(6)] for p in (pi, 1 - pi)]
    scale, pairs = c.integer_pairs(*tables)
    _, best, single, support, dual = c.optimize(pairs)
    ceiling = tuple(Q(x, scale) for x in best)
    baseline = c.evaluate_rule(tables, ceiling, [(Q(1), single)])
    mixed = c.evaluate_rule(tables, ceiling, support)
    scores = {
        rule: assess(device, tables, ceiling, rule)
        for rule in candidates(single, support)
    }
    winner = min(scores, key=lambda r: (scores[r]["worst"], r))
    chosen = scores[winner]
    if not Q(dual, scale) == mixed["worst"] <= chosen["worst"] <= baseline["worst"]:
        raise ArithmeticError("regret bounds violated")
    return {
        "device": device,
        "candidates": len(scores),
        "best_net": ceiling,
        "single": baseline,
        "mixed": mixed,
        "ordered": chosen,
        "actions_by_rank": [[c.ACTIONS[i] for i in row] for row in winner],
        "gain_over_single": baseline["worst"] - chosen["worst"],
        "gap_to_mixed": chosen["worst"] - mixed["worst"],
    }


if __name__ == "__main__":
    report = {
        "cases": [solve(d) for d in DEVICES],
        "fee": c.FEE,
        "order": "Increasing A count, then lexical rank with A before B. Two letters specify choices after an extra A or B.",
        "scope": "Restricted rounding candidates only. Equal conditional rank probabilities require exchangeability and can fail for time-dependent noise.",
    }
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), default=str))
