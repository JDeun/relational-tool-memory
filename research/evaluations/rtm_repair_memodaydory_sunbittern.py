"""SUNBITTERN. Measuring a different source from the one that determined Y.

The exact population law of unpaired readings consists of p and
P(Z=1)=e+(1-2e)q. It contains no overlap x. With independent known
symmetric error e, a matched historical pair gives
P(R=1,Z=1)=e*p+(1-2e)*x. This identifies the coupling for e != 1/2
if both settings used a copy of the same incident and the law transfers.
No finite-sample exact recovery or test-time access to R is assumed.

For any fixed rule, net improvement over the best unprobed answer is
affine in x. The independent coupling is always feasible. There every
paid rule loses at least its fee relative to stopping. Hence taking the
worst endpoint before maximizing can never recommend paying when only
the two marginals are known. A mixed rule with any positive probability
of paying has the same obstruction.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
from typing import NamedTuple

ERROR = Q(1, 8)
COST = Q(1, 64)
RULES = ("0", "1", "00", "01", "10", "11")
METHODS = ("same_source", "independent", "robust", "known")


def interval(p, q):
    return max(Q(), p + q - 1), min(p, q)


def recover(p, joint, error):
    if error == Q(1, 2):
        raise ValueError("uninformative channel")
    return (joint - error * p) / (1 - 2 * error)


def enumerate_pairs(p, q, x, error):
    """Enumerate the eight latent (R,S,noise) cases, then hide S and noise."""
    lo, hi = interval(p, q)
    if not (0 <= p <= 1 and 0 <= q <= 1 and lo <= x <= hi and 0 <= error <= 1):
        raise ValueError("impossible binary law")
    rs = (1 - p - q + x, q - x, p - x, x)
    rz = [Q() for _ in range(4)]
    for r, s, n in product((0, 1), repeat=3):
        rz[2 * r + (s ^ n)] += rs[2 * r + s] * (error if n else 1 - error)
    if sum(rz) != 1 or min(rz) < 0:
        raise ArithmeticError("joint mass")
    return tuple(rz)


class Value(NamedTuple):
    hits: Q
    calls: int
    net: Q
    gain: Q


def value(rz, rule, cost):
    calls = int(len(rule) == 2)
    hits = sum(
        rz[2 * r + z] for r, z in product((0, 1), repeat=2) if r == int(rule[z * calls])
    )
    net = hits - cost * calls
    return Value(hits, calls, net, net - max(sum(rz[:2]), sum(rz[2:])))


def select(laws, cost):
    """Worst over the supplied laws. Stop first, then lexicographic answers."""
    return min(
        RULES,
        key=lambda rule: (
            -min(value(law, rule, cost).gain for law in laws),
            len(rule),
            rule,
        ),
    )


def analytic(p, q, x, error, cost):
    # Per-observation signed target imbalance from the joint moment.
    one = 2 * (error * p + (1 - 2 * error) * x) - (error + (1 - 2 * error) * q)
    zero = 2 * p - 1 - one
    gain = (abs(zero) + abs(one) - abs(2 * p - 1)) / 2 - cost
    if gain > 0:
        return str(int(zero > 0)) + str(int(one > 0)), gain
    return str(int(p > Q(1, 2))), Q()


def example(x, rz, decisions):
    return {
        "x": str(x),
        "paired_r1_z1": str(rz[3]),
        "policies": {
            name: {
                "rule": rule,
                "net": str(v.net),
                "gain": str(v.gain),
                "cost": str(COST * v.calls),
            }
            for name, (rule, v) in decisions.items()
        },
    }


def add(row, score, best):
    row["calls"] += score.calls
    row["cost"] += score.calls * COST
    row["hits"] += score.hits
    row["net"] += score.net
    row["gain_over_stop"] += score.gain
    row["positive"] += int(score.gain > 0)
    row["loss_cases"] += int(score.gain < 0)
    row["loss_below_stop"] += max(Q(), -score.gain)
    row["missed_positive"] += int(best.gain > 0 and score.gain <= 0)
    row["missed_by_stop"] += int(best.gain > 0 and not score.calls)
    row["regret"] += best.net - score.net
    row["matches_optimal_value"] += int(best.net == score.net)


def encode(stats):
    return {
        name: {k: str(x) if isinstance(x, Q) else x for k, x in row.items()}
        for name, row in stats.items()
    }


def study():
    stats = {
        part: {name: Counter() for name in METHODS}
        for part in ("all", "equal_pq", "unequal_pq")
    }
    checks = Counter()
    examples = {}
    for i, j in product(range(1, 8), repeat=2):
        p, q = Q(i, 8), Q(j, 8)
        lo, hi = interval(p, q)
        grid = tuple(Q(k, 8) for k in range(int(8 * lo), int(8 * hi) + 1))
        laws = tuple(enumerate_pairs(p, q, x, ERROR) for x in grid)
        fixed = {
            "same_source": select((enumerate_pairs(p, p, p, ERROR),), COST),
            "independent": select((enumerate_pairs(p, q, p * q, ERROR),), COST),
            "robust": select((laws[0], laws[-1]), COST),
        }
        if (
            fixed["robust"] != select(laws, COST)
            or fixed["robust"] != fixed["independent"]
            or len(fixed["robust"]) != 1
        ):
            raise ArithmeticError("endpoint or independence check")
        for rule in RULES:
            gains = [value(rz, rule, COST).gain for rz in laws]
            if min(gains) != min(gains[0], gains[-1]):
                raise ArithmeticError("nonlinear endpoint comparison")
            checks["endpoint_rule_checks"] += 1
        checks["marginal_pairs"] += 1
        records = []
        for x, rz in zip(grid, laws, strict=True):
            unpaired = (sum(rz[2:]), rz[1] + rz[3])
            if unpaired != (p, ERROR + (1 - 2 * ERROR) * q):
                raise ArithmeticError("marginals changed")
            if recover(p, rz[3], ERROR) != x:
                raise ArithmeticError("paired inversion")
            if enumerate_pairs(p, q, x, Q(1, 2)) != (
                (1 - p) / 2,
                (1 - p) / 2,
                p / 2,
                p / 2,
            ):
                raise ArithmeticError("uninformative paired channel")
            checks["singular_channel_aliases"] += 1
            known = select((rz,), COST)
            decision = {
                name: (rule, value(rz, rule, COST))
                for name, rule in {**fixed, "known": known}.items()
            }
            best = decision["known"][1]
            if (known, best.gain) != analytic(p, q, x, ERROR, COST):
                raise ArithmeticError("closed form differs from latent path sum")
            checks["paired_recoveries"] += 1
            checks["analytic_oracle_checks"] += 1
            checks["worlds"] += 1
            checks["equal_pq" if p == q else "unequal_pq"] += 1
            for name, (_, v) in decision.items():
                if v.net > best.net:
                    raise ArithmeticError("oracle not optimal")
                for part in ("all", "equal_pq" if p == q else "unequal_pq"):
                    add(stats[part][name], v, best)
            records.append((unpaired, x, rz, decision))
        for a, b in combinations(records, 2):
            if a[0] != b[0] or a[2][3] == b[2][3]:
                raise ArithmeticError("paired vs unpaired identifiability")
            checks["indistinguishable_unpaired_distinct_paired"] += 1
            u, v = a[3]["known"][0], b[3]["known"][0]
            conditions = {
                "different_optima": u != v,
                "stop_vs_pay": len(u) != len(v),
                "opposite_paid": {u, v} == {"01", "10"},
            }
            for key, match in conditions.items():
                checks[key] += int(match)
                if match and key not in examples:
                    examples[key] = {
                        "p": str(p),
                        "q": str(q),
                        "z1": str(a[0][1]),
                        "worlds": [example(*r[1:]) for r in (a, b)],
                    }
    return {
        "study": "SUNBITTERN",
        "error": str(ERROR),
        "cost": str(COST),
        "rule_order": RULES,
        "checks": checks,
        "examples": examples,
        "sums_over_grid": {part: encode(data) for part, data in stats.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False, separators=(",", ":")))
