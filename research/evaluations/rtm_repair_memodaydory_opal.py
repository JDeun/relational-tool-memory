"""OPAL. Purchase a noisy linkage report before deciding whether to probe."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_alhena as a
import rtm_repair_memodaydory_zenith as z

USES = {"now": 256, "next": 1024}
ERRORS = (Q(0), Q(1, 16), Q(1, 4), Q(1, 2))
MISSING = (Q(0), Q(1, 4))
PRICES = (Q(0), Q(1, 32), Q(1, 8), Q(1, 2))
DEVICES = ("fresh", "original")
SLOTS = {0: (0,), 7: (1, 2), 8: (3, 4)}
MU = 10**6


def marks(e, m):
    # Equal prior and symmetric error: posterior P(original) equals
    # the indicated likelihood under original, conditional on nonmissing.
    return {
        "0": (e, ((1 - m) * (1 - e), (1 - m) * e)),
        "1": (1 - e, ((1 - m) * e, (1 - m) * (1 - e))),
        "?": (Q(1, 2), (m, m)),
    }


def combine(pair, q):
    return (1 - q) * pair[0] + q * pair[1]


def choose(values):
    return max(SLOTS, key=values.__getitem__)


def inspect(book, rows, q, n):
    mass = sum(rows[0][0])
    assert rows[0][0] == rows[1][0]
    values = {}
    for j, slots in SLOTS.items():
        hit, net = [Q(0), Q(0)], [Q(0), Q(0)]
        for i in slots:
            u = combine([d[i][0] for d in rows], q)
            d = combine([d[i][1] for d in rows], q)
            line = book.raw(Q(u, u + d))
            for k, law in enumerate(rows):
                left, right = law[i]
                hit[k] += Q(left * line[0] + right * line[4], 128 * book.mass * mass)
                net[k] += Q(left * line[3] + right * line[7], 128 * book.mass * mass)
        for k in range(2):
            net[k] -= Q(int(j != 0), 128 * n)
        values[j] = (hit, net)
    action = choose({j: combine(pair[1], q) for j, pair in values.items()})
    return action, values[action], values[0][1][0]


def threshold(plain, branches, n):
    no_info = sum(plain[1][1]) / 2
    with_info = (
        sum(
            weight[k] * report[1][1][k]
            for weight, report in branches.values()
            for k in (0, 1)
        )
        / 2
    )
    return (with_info - no_info) * 128 * n


def plans(book, laws, h, e, m):
    out = []
    for i in range(0, 40, 5):
        rows = [laws[key][h][i : i + 5] for key in DEVICES]
        plain = inspect(book, rows, Q(1, 2), USES[h])
        branches = {
            label: (p, inspect(book, rows, q, USES[h]))
            for label, (q, p) in marks(e, m).items()
        }
        limit = threshold(plain, branches, USES[h])
        if limit < 0 or ((m == 1 or e == Q(1, 2)) and limit):
            raise ArithmeticError("value of observation")
        out.append((Q(sum(rows[0][0]), a.TOTAL), plain, branches, limit))
    return out


def policy(plans, n, c):
    result = {}
    for k, key in enumerate(DEVICES):
        hit = net = mark = baseline = Q(0)
        prob = dict.fromkeys(SLOTS, Q(0))
        for mass, plain, branches, limit in plans:
            baseline += mass * plain[2]
            if c < limit:
                mark += mass
                actions = branches.values()
            else:
                actions = [((1, 1), plain)]
            for weights, (action, (hits, nets), _) in actions:
                w = mass * weights[k]
                hit += w * hits[k]
                net += w * nets[k]
                prob[action] += w
        assert sum(prob.values()) == 1
        probe = 1 - prob[0]
        net -= mark * c / (128 * n)
        result[key] = {
            "F": hit,
            "net": net,
            "probe": probe,
            "mark": mark,
            "prob7": prob[7],
            "prob8": prob[8],
            "cost_mu": MU * (probe + mark * c) / (128 * n),
            "gain_mu": MU * (net - baseline),
        }
    result["both"] = {
        field: sum(result[key][field] for key in DEVICES) / 2
        for field in result["fresh"]
    }
    result["buy"] = [int(c < row[3]) for row in plans]
    return result


def study():
    book = z.compile_book()
    laws = a.laws()
    grid = []
    for h, e, m in product(USES, ERRORS, MISSING):
        options = plans(book, laws, h, e, m)
        prices = {str(c): policy(options, USES[h], c) for c in PRICES}
        values = [p["both"]["net"] for p in prices.values()]
        assert values == sorted(values, reverse=True)
        grid.append(
            {
                "h": h,
                "e": e,
                "m": m,
                "thresholds": [r[3] for r in options],
                "plain": [r[1][0] for r in options],
                "marked": {
                    label: [r[2][label][1][0] for r in options] for label in marks(e, m)
                },
                "prices": prices,
            }
        )
    return grid


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False, default=float))
